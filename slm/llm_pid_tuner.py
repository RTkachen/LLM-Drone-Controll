import csv
import datetime
import json
import os
import time
import requests

# ==============================================================================
# 1. KONFIGURACJA POŁĄCZENIA I KAMPANII
# ==============================================================================
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
LAPTOP_URL = "http://192.168.1.56:5000"
MODEL_NAME = "qwen3:8b"

NUM_TUNING_CYCLES = 10
TRIAL_SIM_TIMEOUT_SEC = 120.0   # limit czasu symulacji na 1 cykl (takeoff + lot)
TRIAL_WALL_TIMEOUT_SEC = 300.0  # limit czasu rzeczywistego (zabezpieczenie przy pauzie Gazebo)
OUTPUT_DIR = "kampanie_pid"

TRAJECTORY_CONFIG = {
    "radius_x": 10.0,
    "radius_y": 6.0,
    "altitude": 5.0,
    "z_amp": 2.0,
    "omega": 0.25,
    "takeoff_sec": 10.0,
    "duration_sec": 25.2,
}

# Dopasowane do karty 8 GB VRAM (~6.8 GB przy num_ctx=8192)
MODEL_OPTIONS = {
    "num_ctx": 8192,
    "num_predict": 4096,
    "temperature": 0.4,     
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.05,
    "num_gpu": 99,
}
KEEP_ALIVE = "30m"

# ==============================================================================
# 2. WSZYSTKIE 13 PARAMETRÓW PID (BEZ SZTUCZNYCH PROGÓW GÓRNYCH)
# ==============================================================================
# Słownik: nazwa_parametru -> precyzja zaokrąglenia (jedyny bezpiecznik: >= 0.0)
TUNABLE_PARAMS = {
    # Pętla zewnętrzna pozycji XY (wyjście: kąt [rad] -> SKALA UŁAMKOWA!)
    "kp_xy": 4, "ki_xy": 4, "kd_xy": 4,
    # Pętla zewnętrzna kursu Yaw (wyjście: prędkość kątowa [rad/s] -> SKALA ~0.5..5)
    "kp_yaw_angle": 3,
    # Tor wysokości Z (wyjście: obroty silników [rad/s] -> SKALA DZIESIĄTKI/SETKI)
    "kp_z": 2, "ki_z": 2, "kd_z": 2,
    # Pętla wewnętrzna orientacji Roll/Pitch (wyjście: [rad/s] -> SKALA DZIESIĄTKI/SETKI)
    "kp_rp": 2, "ki_rp": 2, "kd_rp": 2,
    # Pętla wewnętrzna prędkości kątowej Yaw (wyjście: [rad/s] -> SKALA DZIESIĄTKI/SETKI)
    "kp_yaw": 2, "ki_yaw": 2, "kd_yaw": 2,
}

KPI_FIELDS = [
    "iae_pos_m_s", "rmse_pos_m", "rmse_xy_m", "rmse_z_m",
    "iae_yaw_rad_s", "max_err_yaw_rad",
    "threshold_violation_pct", "overshoot_excess_m_s",
    "max_err_pos_m", "max_err_xy_m", "max_err_z_m",
    "control_tv_rad_s_per_s", "motor_saturation_pct",
    "completion_pct", "crashed", "crash_time_sec", "crash_reason",
]

# ==============================================================================
# 3. SCHEMATY JSON (DECYSJA CYKLU + PODSUMOWANIE PO 10. CYKLU)
# ==============================================================================
PARAM_SCHEMA_PROPS = {name: {"type": "number"} for name in TUNABLE_PARAMS}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "analiza_kpi_osobno": {"type": "string"},
        "wnioski_z_historii": {"type": "string"},
        "plan_korekty": {"type": "string"},
        "najlepszy_cykl_dotychczas": {"type": "integer"},
        "baza_cykl_nr": {"type": "integer"},
        "nowe_nastawy": {
            "type": "object",
            "properties": PARAM_SCHEMA_PROPS,
            "required": list(TUNABLE_PARAMS.keys()),
        },
    },
    "required": [
        "analiza_kpi_osobno", "wnioski_z_historii", "plan_korekty",
        "najlepszy_cykl_dotychczas", "baza_cykl_nr", "nowe_nastawy"
    ]
}

FINAL_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "najlepszy_cykl_koncowy": {"type": "integer"},
        "uzasadnienie_wyboru": {"type": "string"},
        "podsumowanie_kampanii": {"type": "string"},
    },
    "required": ["najlepszy_cykl_koncowy", "uzasadnienie_wyboru", "podsumowanie_kampanii"]
}

# Przypominajka doklejana na końcu wiadomości każdego cyklu
REMINDER_JSON = {
    "format": "W 'nowe_nastawy' wpisz pełne, docelowe wartości nieujemne (>= 0.0) dla wszystkich 13 parametrów. Parametry, których nie zmieniasz, przepisz dokładnie z wybranego cyklu bazowego ('baza_cykl_nr').",
    "zwiezle_myslenie": "Myśl konkretnie i zwięźle (do ok. 350 słów), aby zmieścić cały JSON w limicie tokenów."
}

# ==============================================================================
# 4. PROMPT WSTĘPNY (MODEL SDF + KASKADA WEW/ZEW + SKALE + JEDNOLITE KPI)
# ==============================================================================
SYSTEM_PROMPT = """Jesteś inżynierem strojącym regulator PID czterowirnikowca X3 w symulatorze Gazebo (ROS 2). Masz 10 cykli testowych, aby na podstawie obserwacji wyników z kolejnych lotów jak najlepiej dostroić drona.

1. OBIEKT I ŚRODOWISKO
- Dron to czterowirnikowiec w układzie X o masie ok. 1.52 kg i rozpiętości ok. 0.47 m. W symulacji działa grawitacja oraz wiatr.
- Konstrukcja nie jest w pełni symetryczna pod względem bezwładności: dron najłatwiej obraca się wokół osi przechyłu bocznego (Roll, Ixx=0.035), znacznie trudniej wokół osi pochylenia przód-tył (Pitch, Iyy=0.070), a największą bezwładność ma w obrocie wokół osi pionowej (Yaw, Izz=0.098).
- Cztery silniki pracują w zakresie od 0 do 800 rad/s. Do samego utrzymania drona w powietrzu potrzeba ok. 660 rad/s na wirnik (reszta to zapas mocy na manewry i przyspieszanie).

2. JAK ZBUDOWANY JEST REGULATOR (13 PARAMETRÓW)
Regulator działa z częstotliwością 50 Hz w układzie kaskadowym (dwie warstwy o różnych jednostkach wyjścia):
- Pętla zewnętrzna pozycji XY (kp_xy, ki_xy, kd_xy): na podstawie błędu pozycji w metrach wylicza zadany kąt przechyłu drona w radianach (ograniczony do ok. 20 stopni). Dlatego te trzy wzmocnienia są bardzo małymi ułamkami.
- Pętla zewnętrzna kursu (kp_yaw_angle): na podstawie błędu kierunku patrzenia dziobu w radianach wylicza zadaną prędkość obrotu w rad/s.
- Pętle wewnętrzne orientacji Roll/Pitch (kp_rp, ki_rp, kd_rp), prędkości obrotu Yaw (kp_yaw, ki_yaw, kd_yaw) oraz niezależny tor wysokości Z (kp_z, ki_z, kd_z): wyliczają bezpośrednio korekty prędkości obrotowej silników w rad/s, więc ich wartości są rzędu dziesiątek lub setek.

3. PRZEBIEG LOTU I CEL
W każdym cyklu dron startuje z ziemi na punkt początkowy, a następnie przelatuje po wymagającej, dynamicznej trajektorii 3D, jednocześnie obracając dziób w kierunku lotu.
Twoim celem jest jak najdokładniejsze i możliwie płynne śledzenie całej trajektorii — bez wywrotek, bez nadmiernego szarpania silnikami i bez ciągłego dobijania napędów do limitu mocy.

4. CO OZNACZAJĄ OTRZYMYWANE WSKAŹNIKI KPI
Po każdym locie dostajesz pełną historię dotychczasowych prób oraz zestaw pomiarów:
- iae_pos_m_s [m*s] – skumulowany błąd odległości 3D z całego lotu (im mniej, tym lepiej).
- rmse_pos_m, rmse_xy_m, rmse_z_m [m] – błąd średniokwadratowy 3D, poziomy (XY) oraz pionowy (Z) (im mniej, tym lepiej).
- iae_yaw_rad_s [rad*s], max_err_yaw_rad [rad] – skumulowany i maksymalny błąd kierunku patrzenia dziobu (im mniej, tym lepiej).
- threshold_violation_pct [%], overshoot_excess_m_s [m*s] – procent czasu poza wąskim korytarzem wokół zadanej trasy oraz skumulowana nadwyżka poza tym korytarzem (im mniej, tym lepiej).
- max_err_pos_m, max_err_xy_m, max_err_z_m [m] – największe chwilowe odchylenia w 3D, poziomie i pionie (im mniej, tym lepiej).
- control_tv_rad_s_per_s [(rad/s)/s] – miara gwałtowności zmian prędkości wszystkich 4 silników na sekundę (im mniej, tym płynniejsza praca napędu).
- motor_saturation_pct [%] – procent czasu, gdy co najmniej jeden silnik pracuje na maksymalnym limicie mocy (im bliżej 0%, tym większy zapas bezpieczeństwa).
- completion_pct [%] – jaki procent trasy dron zdążył przelecieć (cel: 100%).
- crashed [bool], crash_time_sec [s], crash_reason – czy dron wywrócił się (przechył > 80 stopni). Jeśli true, pozostałe metryki pochodzą z fragmentu lotu przed wywrotką; w kolejnym cyklu wybierz stabilną bazę z historii.

5. TWOJE ZADANIE W KAŻDYM CYKLU
Samodzielnie przeanalizuj wszystkie metryki z historii, wyciągnij własne wnioski z tego, jak dron zareagował na poprzednie zmiany, i zaproponuj kolejny zestaw 13 nieujemnych nastaw PID. Pisz uzasadnienie jasno i konkretnie po polsku."""

# ==============================================================================
# 5. WALIDACJA NASTAW I TRWAŁY ZAPIS WSZYSTKICH CYKLI (JSON + CSV + YAML)
# ==============================================================================
def extract_target_params(base_params: dict, llm_json: dict) -> dict:
    """Odczytuje bezpośrednie wartości wszystkich 13 nastaw (jedyny bezpiecznik: >= 0.0)."""
    proposed = llm_json.get("nowe_nastawy", {})
    next_params = {}
    for name, precision in TUNABLE_PARAMS.items():
        raw_val = proposed.get(name, base_params[name])
        val = max(0.0, float(raw_val))
        next_params[name] = round(val, precision)
    return next_params


def clean_json_response(raw_text: str) -> dict:
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


def save_ros2_yaml(filepath: str, full_params: dict, comment_header: str = ""):
    lines = []
    if comment_header:
        for line in comment_header.splitlines():
            lines.append(f"# {line}")
    lines.append("regulator_node:")
    lines.append("  ros__parameters:")
    for k, v in full_params.items():
        lines.append(f"    {k}: {v}")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_history_csv(filepath: str, records: list):
    """Zapisuje WSZYSTKIE cykle (0..N): wszystkie 13 nastaw PID + wszystkie KPI."""
    param_names = list(TUNABLE_PARAMS.keys())
    fieldnames = ["cykl", "baza_cykl_nr"] + param_names + KPI_FIELDS
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = {
                "cykl": r["trial_id"],
                "baza_cykl_nr": r.get("base_trial_id", ""),
            }
            for p in param_names:
                row[p] = r["pid_params"].get(p, "")
            k = r["kpi"]
            for kf in KPI_FIELDS:
                row[kf] = k.get(kf, "")
            writer.writerow(row)


# ==============================================================================
# 6. KOMUNIKACJA Z MOST_AI (LAPTOP) I OLLAMA (PC)
# ==============================================================================
def fetch_all_pid_params() -> dict:
    res = requests.get(f"{LAPTOP_URL}/params", timeout=5)
    res.raise_for_status()
    return res.json()


def set_pid_params_on_laptop(params: dict):
    res = requests.post(f"{LAPTOP_URL}/set_params", json=params, timeout=5)
    res.raise_for_status()


def run_single_trial(trial_id: int, pid_params: dict, reset_state: bool = False) -> dict:
    print(f"\n>>> [CYKL #{trial_id}] Start trajektorii | PID: {pid_params}")
    payload = {
        "trial_id": trial_id,
        "pid_params": pid_params,
        "trajectory": TRAJECTORY_CONFIG,
        "reset_state": reset_state,
    }
    res = requests.post(f"{LAPTOP_URL}/run_trial", json=payload, timeout=10)
    res.raise_for_status()

    wall_t0 = time.time()
    last_print = 0.0
    while True:
        time.sleep(1.0)
        poll = requests.get(f"{LAPTOP_URL}/trial_result", timeout=5)
        poll.raise_for_status()
        state = poll.json()

        if state.get("status") == "finished" and state.get("kpi_report") is not None:
            return state["kpi_report"]

        elapsed_sim = float(state.get("elapsed_sim_sec", 0.0))
        elapsed_wall = time.time() - wall_t0

        if elapsed_wall - last_print >= 5.0:
            pos = state.get("position", {})
            print(
                f"    ... [t_sim={elapsed_sim:5.1f}s | wall={elapsed_wall:4.0f}s] "
                f"faza={state.get('phase')} | pos=({pos.get('x')}, {pos.get('y')}, {pos.get('z')})"
            )
            last_print = elapsed_wall

        if elapsed_sim > TRIAL_SIM_TIMEOUT_SEC or elapsed_wall > TRIAL_WALL_TIMEOUT_SEC:
            requests.post(f"{LAPTOP_URL}/stop", timeout=5)
            raise TimeoutError(
                f"Cykl #{trial_id} przekroczył limit (t_sim={elapsed_sim:.1f}s, wall={elapsed_wall:.0f}s)."
            )


def compact_history_for_llm(records: list) -> str:
    """Czytelny dla 8B format klucz=wartość (zero przesuwania kolumn jak w CSV)."""
    lines = []
    for r in records:
        k = r["kpi"]
        p = r["pid_params"]
        pid_str = (
            f"kp_xy={p['kp_xy']} ki_xy={p['ki_xy']} kd_xy={p['kd_xy']} | "
            f"kp_yaw_angle={p['kp_yaw_angle']} | "
            f"kp_z={p['kp_z']} ki_z={p['ki_z']} kd_z={p['kd_z']} | "
            f"kp_rp={p['kp_rp']} ki_rp={p['ki_rp']} kd_rp={p['kd_rp']} | "
            f"kp_yaw={p['kp_yaw']} ki_yaw={p['ki_yaw']} kd_yaw={p['kd_yaw']}"
        )
        kpi_str = (
            f"RMSE_3D={k['rmse_pos_m']} RMSE_XY={k['rmse_xy_m']} RMSE_Z={k['rmse_z_m']} "
            f"IAE_3D={k['iae_pos_m_s']} IAE_Yaw={k['iae_yaw_rad_s']} MaxYaw={k['max_err_yaw_rad']} "
            f"PozaKor={k['threshold_violation_pct']}% Nadw={k['overshoot_excess_m_s']} "
            f"MaxXY={k['max_err_xy_m']} MaxZ={k['max_err_z_m']} "
            f"TV={k['control_tv_rad_s_per_s']} Sat={k['motor_saturation_pct']}% "
            f"Ukoncz={k.get('completion_pct')}% Crash={k['crashed']}"
        )
        lines.append(f"Cykl #{r['trial_id']} (baza={r.get('base_trial_id')}): PID[{pid_str}] => KPI[{kpi_str}]")
    return "\n".join(lines)


def call_ollama_structured(user_payload_dict: dict, schema: dict, max_retries: int = 3) -> tuple:
    last_error = None
    for attempt in range(1, max_retries + 1):
        # W 1. i 2. próbie pełne myślenie; w 3. (ratunkowej) bez think, żeby nie stracić kampanii
        use_think = (attempt < max_retries)
        req_payload = dict(user_payload_dict)
        if attempt > 1:
            req_payload["uwaga_ponowienie"] = (
                "Poprzednia odpowiedź została ucięta przed końcem JSON! "
                "Skróć wewnętrzne rozumowanie o połowę i napisz zwięzłe pola tekstowe."
            )

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(req_payload, ensure_ascii=False, separators=(",", ":"))},
            ],
            "stream": False,
            "think": use_think,
            "options": MODEL_OPTIONS,
            "keep_alive": KEEP_ALIVE,
            "format": schema,
        }

        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=240)
            response.raise_for_status()
            data = response.json()
            msg = data.get("message", {})
            raw_thinking = msg.get("thinking", "")
            raw_content = msg.get("content", "")

            if not raw_content.strip():
                raise ValueError(f"Pusty JSON (done_reason={data.get('done_reason')})")

            parsed = clean_json_response(raw_content)
            return parsed, raw_thinking, data

        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            p_tok = data.get("prompt_eval_count", "?") if "data" in locals() else "?"
            e_tok = data.get("eval_count", "?") if "data" in locals() else "?"
            done = data.get("done_reason", "?") if "data" in locals() else "?"
            print(
                f" -> [OSTRZEŻENIE LLM próba {attempt}/{max_retries}]: {exc} "
                f"(prompt={p_tok}, eval={e_tok}, done={done}, think={use_think}) — ponawiam..."
            )

    raise RuntimeError(f"Nie udało się uzyskać poprawnego JSON-a po {max_retries} próbach: {last_error}")


def ask_llm_for_cycle(records: list, cycle_num: int, total_cycles: int) -> tuple:
    user_payload = {
        "etap": f"Przygotowanie nastaw na cykl {cycle_num} z {total_cycles}",
        "dostepne_cykle": [r["trial_id"] for r in records],
        "historia": compact_history_for_llm(records),
        "przypomnienie": REMINDER_JSON,
    }
    return call_ollama_structured(user_payload, DECISION_SCHEMA)


def ask_llm_final_summary(records: list) -> tuple:
    user_payload = {
        "etap": "KONIEC KAMPANII — wybierz najlepszy cykl ze WSZYSTKICH (0..10) i podsumuj wnioski.",
        "dostepne_cykle": [r["trial_id"] for r in records],
        "historia": compact_history_for_llm(records),
        "przypomnienie": {
            "zadanie": "Wskaż 'najlepszy_cykl_koncowy' (crashed=false), uzasadnij liczbami KPI i podsumuj zależności fizyczne."
        }
    }
    return call_ollama_structured(user_payload, FINAL_SUMMARY_SCHEMA)


def print_kpi_line(trial_id: int, kpi: dict):
    print(
        f"<<< [KPI #{trial_id}] "
        f"RMSE_XY={kpi['rmse_xy_m']:.4f}m | RMSE_Z={kpi['rmse_z_m']:.4f}m | "
        f"IAE_3D={kpi['iae_pos_m_s']:.2f} | IAE_Yaw={kpi['iae_yaw_rad_s']:.3f} | "
        f"PozaKor={kpi['threshold_violation_pct']:.1f}% | MaxXY={kpi['max_err_xy_m']:.3f}m | "
        f"TV={kpi['control_tv_rad_s_per_s']:.1f} | Sat={kpi['motor_saturation_pct']:.1f}% | "
        f"Crash={kpi['crashed']}"
    )


def print_token_diag(diag_data: dict):
    p_tok = diag_data.get("prompt_eval_count", 0)
    e_tok = diag_data.get("eval_count", 0)
    total_tok = p_tok + e_tok
    ctx = MODEL_OPTIONS["num_ctx"]
    tok_s = e_tok / max(1e-9, diag_data.get("eval_duration", 1) / 1e9)
    print(
        f"[DIAG LLM]: wejście={p_tok} tok + wyjście={e_tok} tok = {total_tok}/{ctx} "
        f"({100.0 * total_tok / ctx:.1f}% kontekstu) | {tok_s:.1f} tok/s | done={diag_data.get('done_reason')}"
    )


def save_campaign_json(filepath: str, records: list, best_id: int, final_summary=None):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL_NAME,
            "think_enabled": True,
            "num_ctx": MODEL_OPTIONS["num_ctx"],
            "trajectory": TRAJECTORY_CONFIG,
            "ai_selected_best_trial_id": best_id,
            "final_summary": final_summary,
            "records": records,
        }, f, indent=2, ensure_ascii=False)

def wait_for_bridge(timeout_sec: float = 60.0):
    """Czeka, aż most_ai na laptopie znów odpowie po restarcie Gazebo i kampania.launch.py."""
    print("Oczekiwanie na gotowość most_ai...")
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        try:
            r = requests.get(f"{LAPTOP_URL}/state", timeout=2)
            if r.status_code == 200:
                print("Most AI gotowy.")
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(1.0)
    raise TimeoutError("Most AI nie odpowiedział po restarcie.")

def auto_recover_drone_on_laptop() -> bool:
    """Prosi most_ai o automatyczne postawienie drona w Gazebo (bez resetu /clock)."""
    print(" -> [AUTO-RECOVERY] Automatyczne stawianie drona do pionu w Gazebo...")
    try:
        res = requests.post(f"{LAPTOP_URL}/recover", timeout=20)
        data = res.json()
        if res.status_code == 200 and data.get("status") == "ok":
            print(f" -> [AUTO-RECOVERY] OK ({data.get('service')}, encja={data.get('entity')}). Kontynuuję kampanię!")
            return True
        print(f" -> [AUTO-RECOVERY BŁĄD]: {data}")
        return False
    except requests.exceptions.RequestException as e:
        print(f" -> [AUTO-RECOVERY BŁĄD SIECI]: {e}")
        return False


# ==============================================================================
# 7. GŁÓWNA PĘTLA KAMPANII (CYKL 0 BASELINE + 10 CYKLI + PODSUMOWANIE)
# ==============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(OUTPUT_DIR, f"kampania_{ts}.json")
    csv_path = os.path.join(OUTPUT_DIR, f"historia_{ts}.csv")
    yaml_path = os.path.join(OUTPUT_DIR, f"wybrane_nastawy_{ts}.yaml")

    print(f"=== KAMPANIA STROJENIA PID — 13 PARAMETRÓW ({MODEL_NAME}, ctx={MODEL_OPTIONS['num_ctx']}, think=True) ===")
    all_initial_params = fetch_all_pid_params()
    initial_tunable = {k: float(all_initial_params[k]) for k in TUNABLE_PARAMS}
    print(f"Początkowe nastawy (13 param.): {initial_tunable}")

    records = []

    # ---------------- CYKL 0: BASELINE ----------------
    baseline_kpi = run_single_trial(0, initial_tunable, reset_state=False)
    records.append({
        "trial_id": 0,
        "base_trial_id": None,
        "pid_params": initial_tunable,
        "kpi": baseline_kpi,
        "llm_decision": None,
        "raw_thinking": None,
    })
    print_kpi_line(0, baseline_kpi)
    save_campaign_json(json_path, records, 0)
    save_history_csv(csv_path, records)

    need_reset = bool(baseline_kpi.get("crashed", False))
    ai_best_trial_id = 0

    # ---------------- CYKLE 1..10 ----------------
    for cycle in range(1, NUM_TUNING_CYCLES + 1):

        print(f"\n================ CYKL {cycle}/{NUM_TUNING_CYCLES} (MYŚLENIE AI...) ================")
        llm_decision, raw_thinking, diag_data = ask_llm_for_cycle(records, cycle, NUM_TUNING_CYCLES)
        print_token_diag(diag_data)

        if raw_thinking:
            preview = raw_thinking.strip()
            print(f"[WEWNĘTRZNE MYŚLENIE ({len(preview)} znaków)]:")
            print(preview[:700] + ("...\n(pełna treść zapisana w JSON)" if len(preview) > 700 else ""))

        print(f"\n[ANALIZA KPI]:  {llm_decision['analiza_kpi_osobno']}")
        print(f"[WNIOSKI]:      {llm_decision['wnioski_z_historii']}")
        print(f"[PLAN KOREKTY]: {llm_decision['plan_korekty']}")

        valid_ids = {r["trial_id"]: r for r in records}
        req_best = int(llm_decision.get("najlepszy_cykl_dotychczas", ai_best_trial_id))
        if req_best in valid_ids and not valid_ids[req_best]["kpi"].get("crashed", False):
            ai_best_trial_id = req_best

        base_id = int(llm_decision.get("baza_cykl_nr", records[-1]["trial_id"]))
        if base_id not in valid_ids or valid_ids[base_id]["kpi"].get("crashed", False):
            base_id = ai_best_trial_id

        base_params = valid_ids[base_id]["pid_params"]
        next_params = extract_target_params(base_params, llm_decision)

        changes_str = ", ".join(
            f"{k}: {base_params[k]} -> {next_params[k]}"
            for k in TUNABLE_PARAMS
            if abs(next_params[k] - base_params[k]) > 1e-9
        ) or "brak zmian"
        print(f"[BAZA=Cykl #{base_id} | Najlepszy wg AI=Cykl #{ai_best_trial_id}] Zmiany: {changes_str}")

        kpi = run_single_trial(cycle, next_params, reset_state=need_reset)
        need_reset = bool(kpi.get("crashed", False))

        records.append({
            "trial_id": cycle,
            "base_trial_id": base_id,
            "pid_params": next_params,
            "kpi": kpi,
            "llm_decision": llm_decision,
            "raw_thinking": raw_thinking,
        })
        print_kpi_line(cycle, kpi)

        save_campaign_json(json_path, records, ai_best_trial_id)
        save_history_csv(csv_path, records)

        if not auto_recover_drone_on_laptop():
            input("Reset ręczny w Gazebo + restart kampania.launch.py, potem wciśnij ENTER...")
            wait_for_bridge()

    # ---------------- KOŃCOWA OCENA PO CYKLU 10 ----------------
    print("\n================ KOŃCOWA ANALIZA WSZYSTKICH CYKLI (0..10) ================")
    final_summary, final_thinking, final_diag = ask_llm_final_summary(records)
    print_token_diag(final_diag)

    valid_ids = {r["trial_id"]: r for r in records}
    chosen_id = int(final_summary.get("najlepszy_cykl_koncowy", ai_best_trial_id))
    if chosen_id in valid_ids and not valid_ids[chosen_id]["kpi"].get("crashed", False):
        ai_best_trial_id = chosen_id

    print(f"[WYBRANY CYKL]: #{ai_best_trial_id}")
    print(f"[UZASADNIENIE]: {final_summary['uzasadnienie_wyboru']}")
    print(f"[PODSUMOWANIE]: {final_summary['podsumowanie_kampanii']}")

    save_campaign_json(
        json_path,
        records,
        ai_best_trial_id,
        final_summary={"decision": final_summary, "raw_thinking": final_thinking},
    )

    # ---------------- TABELA PODSUMOWUJĄCA I ZAPIS YAML ----------------
    print("\n==================== TABELA KAMPANII (WSZYSTKIE CYKLE) ====================")
    print(f"{'Cykl':>4} | {'RMSE_XY':>7} | {'RMSE_Z':>6} | {'IAE_Yaw':>7} | {'PozaKor%':>8} | {'MaxXY':>6} | {'TV':>6} | {'Sat%':>5} | {'Crash'}")
    print("-" * 82)
    for r in records:
        k = r["kpi"]
        mark = "*" if r["trial_id"] == ai_best_trial_id else " "
        print(
            f"{mark}{r['trial_id']:>3} | {k['rmse_xy_m']:>7.4f} | {k['rmse_z_m']:>6.4f} | "
            f"{k['iae_yaw_rad_s']:>7.3f} | {k['threshold_violation_pct']:>7.2f}% | "
            f"{k['max_err_xy_m']:>6.3f} | {k['control_tv_rad_s_per_s']:>6.1f} | "
            f"{k['motor_saturation_pct']:>4.1f}% | {k['crashed']}"
        )

    best_rec = valid_ids[ai_best_trial_id]
    final_full_params = dict(all_initial_params)
    final_full_params.update(best_rec["pid_params"])

    save_ros2_yaml(
        yaml_path,
        final_full_params,
        comment_header=(
            f"Wygenerowano z kampanii PID ({ts}), model={MODEL_NAME}\n"
            f"Wybrany cykl: #{ai_best_trial_id} | RMSE_XY={best_rec['kpi']['rmse_xy_m']}m | "
            f"RMSE_Z={best_rec['kpi']['rmse_z_m']}m | IAE_Yaw={best_rec['kpi']['iae_yaw_rad_s']}"
        )
    )

    set_pid_params_on_laptop(best_rec["pid_params"])
    print(f"\nWgrano do /regulator_node nastawy z cyklu #{ai_best_trial_id}: {best_rec['pid_params']}")
    print("Zapisane pliki kampanii:")
    print(f"  - Pełny log wszystkich 11 cykli + myślenie (JSON): {os.path.abspath(json_path)}")
    print(f"  - Tabela wszystkich 11 ciągów nastaw i KPI (CSV):  {os.path.abspath(csv_path)}")
    print(f"  - Zwycięskie parametry ROS 2 (YAML):               {os.path.abspath(yaml_path)}")

if __name__ == '__main__':
    main()
