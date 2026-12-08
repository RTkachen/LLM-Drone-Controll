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
    "takeoff_sec": 6.0,
    "duration_sec": 25.2,
}

MODEL_OPTIONS = {
    "num_ctx": 8192,
    "num_predict": 4096,    # duży zapas na pełny łańcuch myślowy (thinking) + końcowy JSON
    "temperature": 0.2,     # lekkie urozmaicenie hipotez w trakcie rozumowania
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.05,
    "num_gpu": 99,
    "seed": 42
}
KEEP_ALIVE = "30m"

# ==============================================================================
# 2. STROJONE PARAMETRY I PRZELICZNIK PROCENTOWY W PYTHONIE
# ==============================================================================
# Model podaje wyłącznie zmianę procentową [-50%, +50%], a Python robi arytmetykę i clamp.
MAX_STEP_PCT = 50.0

TUNABLE_PARAMS = {
    "kp_xy":        {"min": 0.05, "max": 0.50,  "zero_base": 0.05,  "precision": 4},
    "ki_xy":        {"min": 0.00, "max": 0.08,  "zero_base": 0.01,  "precision": 4},
    "kd_xy":        {"min": 0.01, "max": 0.35,  "zero_base": 0.02,  "precision": 4},
    "kp_z":         {"min": 30.0, "max": 130.0, "zero_base": 10.0,  "precision": 2},
    "kd_z":         {"min": 20.0, "max": 110.0, "zero_base": 10.0,  "precision": 2},
    "kp_yaw_angle": {"min": 0.50, "max": 5.00,  "zero_base": 0.50,  "precision": 3},
}

# ==============================================================================
# 3. SCHEMAT JSON (ANALIZA KAŻDEGO KPI + ZMIANY PROCENTOWE)
# ==============================================================================
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "analiza_kpi_osobno": {"type": "string"},
        "wnioski_z_historii": {"type": "string"},
        "plan_korekty": {"type": "string"},
        "najlepszy_cykl_dotychczas": {"type": "integer"},
        "baza_cykl_nr": {"type": "integer"},
        "kp_xy_zmiana_pct": {"type": "number"},
        "ki_xy_zmiana_pct": {"type": "number"},
        "kd_xy_zmiana_pct": {"type": "number"},
        "kp_z_zmiana_pct": {"type": "number"},
        "kd_z_zmiana_pct": {"type": "number"},
        "kp_yaw_angle_zmiana_pct": {"type": "number"},
    },
    "required": [
        "analiza_kpi_osobno", "wnioski_z_historii", "plan_korekty",
        "najlepszy_cykl_dotychczas", "baza_cykl_nr",
        "kp_xy_zmiana_pct", "ki_xy_zmiana_pct", "kd_xy_zmiana_pct",
        "kp_z_zmiana_pct", "kd_z_zmiana_pct", "kp_yaw_angle_zmiana_pct"
    ]
}

SYSTEM_PROMPT = """Jesteś inżynierem automatyki strojącym kaskadowy regulator PID drona X3 w ROS 2 (trajektoria 3D).
Analizujesz WSZYSTKIE 7 wskaźników KPI niezależnie (nie ma jednej zagregowanej oceny):
1. Dokładność 3D: iae_pos_m_s, rmse_pos_m, rmse_xy_m (poziom), rmse_z_m (wysokość) — cel: jak najniższe.
2. Patrzenie dziobu (Yaw): iae_yaw_rad_s, max_err_yaw_rad — cel: jak najniższe.
3. Korytarz bezpieczeństwa: threshold_violation_pct (% czasu poza ±0.25m XY / ±0.20m Z) i overshoot_excess_m_s — cel: jak najniższe.
4. Najgorsze wybicie: max_err_pos_m, max_err_xy_m, max_err_z_m — cel: brak dużych przestrzeliwań.
5. Kultura pracy silników: control_tv_rad_s_per_s (szarpnięcia) — pilnuj, aby nie rosło gwałtownie (optymalnie < 400, alarm > 600).
6. Saturacja napędu: motor_saturation_pct — cel: bliska 0% (powyżej 5% oznacza zbyt agresywne nastawy).
7. Bezpieczeństwo: crashed (True = dyskwalifikacja, musisz cofnąć bazę do stabilnego cyklu i zmniejszyć agresywne wzmocnienia).

ZASADY PRACY:
- NIE obliczasz nowych wartości liczbowych parametrów PID — robi to Python.
- Wybierasz numer cyklu bazowego ("baza_cykl_nr" z dotychczasowej historii, od którego startujesz kolejną zmianę) oraz wskazujesz "najlepszy_cykl_dotychczas".
- Dla każdego z 6 parametrów podajesz wyłącznie ZMIANĘ PROCENTOWĄ w zakresie od -50 do +50 (np. 25 oznacza +25%, -15 oznacza -15%, 0 oznacza bez zmian).
- Jeśli parametr wynosi obecnie 0.0 (np. ki_xy=0.0) i chcesz go delikatnie włączyć, podaj dodatni procent (np. 15 lub 25) — Python aktywuje go od małej wartości startowej.
- Zmieniaj świadomie 1-3 parametry na cykl, żeby móc jednoznacznie ocenić efekt każdej decyzji.
- Pisz analizę konkretnie po polsku, odnosząc się do liczb z raportu KPI."""


# ==============================================================================
# 4. PRZELICZANIE PROCENTOWE I TRWAŁY ZAPIS (JSON + CSV + YAML ROS 2)
# ==============================================================================
def apply_percent_changes(base_params: dict, llm_json: dict) -> tuple:
    """Przelicza zmiany procentowe modelu na dokładne wartości PID w bezpiecznych granicach."""
    new_params = {}
    applied_pcts = {}

    for name, cfg in TUNABLE_PARAMS.items():
        old_val = float(base_params[name])
        raw_pct = float(llm_json.get(f"{name}_zmiana_pct", 0.0))
        pct = max(-MAX_STEP_PCT, min(MAX_STEP_PCT, raw_pct))

        if abs(pct) < 1e-6:
            val = old_val
        elif old_val == 0.0:
            # Start z zera proporcjonalny do zadanego procentu (np. +25% -> 0.25 * zero_base)
            val = cfg["zero_base"] * (pct / 100.0) if pct > 0.0 else 0.0
        else:
            val = old_val * (1.0 + pct / 100.0)
            if cfg["min"] == 0.0 and pct < 0.0 and val < cfg["zero_base"] * 0.05:
                val = 0.0

        val = max(cfg["min"], min(cfg["max"], val))
        new_params[name] = round(val, cfg["precision"])
        applied_pcts[name] = round(pct, 1)

    return new_params, applied_pcts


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
    """Zapisuje nastawy w formacie gotowym dla `ros2 param load /regulator_node plik.yaml`."""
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
    """Zapisuje płaską tabelę: każdy wiersz to jeden cykl (ciąg nastaw PID + wszystkie KPI)."""
    fieldnames = [
        "cykl", "baza_cykl_nr",
        "kp_xy", "ki_xy", "kd_xy", "kp_z", "kd_z", "kp_yaw_angle",
        "iae_pos_m_s", "rmse_pos_m", "rmse_xy_m", "rmse_z_m",
        "iae_yaw_rad_s", "max_err_yaw_rad",
        "threshold_violation_pct", "overshoot_excess_m_s",
        "max_err_pos_m", "max_err_xy_m", "max_err_z_m",
        "control_tv_rad_s_per_s", "motor_saturation_pct",
        "crashed", "crash_reason"
    ]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = {
                "cykl": r["trial_id"],
                "baza_cykl_nr": r.get("base_trial_id", ""),
            }
            for p in TUNABLE_PARAMS:
                row[p] = r["pid_params"].get(p, "")
            k = r["kpi"]
            for kf in fieldnames[8:]:
                row[kf] = k.get(kf, "")
            writer.writerow(row)


# ==============================================================================
# 5. KOMUNIKACJA Z MOST_AI (LAPTOP) I OLLAMA (PC)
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


def compact_history_for_llm(records: list) -> list:
    """Pełna tabela wszystkich 7 KPI i nastaw PID dla każdego dotychczasowego cyklu."""
    out = []
    for r in records:
        k = r["kpi"]
        out.append({
            "cykl": r["trial_id"],
            "nastawy_pid": r["pid_params"],
            "kpi": {
                "iae_pos_m_s": k.get("iae_pos_m_s"),
                "rmse_pos_m": k.get("rmse_pos_m"),
                "rmse_xy_m": k.get("rmse_xy_m"),
                "rmse_z_m": k.get("rmse_z_m"),
                "iae_yaw_rad_s": k.get("iae_yaw_rad_s"),
                "max_err_yaw_rad": k.get("max_err_yaw_rad"),
                "threshold_violation_pct": k.get("threshold_violation_pct"),
                "overshoot_excess_m_s": k.get("overshoot_excess_m_s"),
                "max_err_xy_m": k.get("max_err_xy_m"),
                "max_err_z_m": k.get("max_err_z_m"),
                "control_tv_rad_s_per_s": k.get("control_tv_rad_s_per_s"),
                "motor_saturation_pct": k.get("motor_saturation_pct"),
                "crashed": k.get("crashed"),
                "crash_reason": k.get("crash_reason"),
            }
        })
    return out


def ask_llm_with_thinking(records: list, cycle_num: int, total_cycles: int) -> tuple:
    user_payload = json.dumps({
        "etap_kampanii": f"Przygotowanie nastaw na cykl {cycle_num} z {total_cycles}",
        "dostepne_cykle_do_wyboru_bazy": [r["trial_id"] for r in records],
        "historia_cykli_pid_i_kpi": compact_history_for_llm(records),
        "limity_parametrow_w_pythonie": {k: [v["min"], v["max"]] for k, v in TUNABLE_PARAMS.items()},
        "dozwolony_zakres_zmiany_pct": [-MAX_STEP_PCT, MAX_STEP_PCT],
    }, ensure_ascii=False)

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
        "stream": False,
        "think": True,          # PEŁNE ROZUMOWANIE QWEN3 WŁĄCZONE
        "options": MODEL_OPTIONS,
        "keep_alive": KEEP_ALIVE,
        "format": JSON_SCHEMA,
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    response.raise_for_status()
    data = response.json()
    msg = data.get("message", {})
    raw_thinking = msg.get("thinking", "")
    raw_content = msg.get("content", "")

    if not raw_content.strip():
        raise ValueError(
            f"Pusty JSON po etapie thinking (done_reason={data.get('done_reason')}). "
            f"Zwiększ num_predict (obecnie {MODEL_OPTIONS['num_predict']})."
        )

    parsed = clean_json_response(raw_content)
    return parsed, raw_thinking, data


def print_kpi_line(trial_id: int, kpi: dict):
    print(
        f"<<< [KPI #{trial_id}] "
        f"RMSE_XY={kpi['rmse_xy_m']:.4f}m | RMSE_Z={kpi['rmse_z_m']:.4f}m | "
        f"IAE_3D={kpi['iae_pos_m_s']:.2f} | IAE_Yaw={kpi['iae_yaw_rad_s']:.3f} | "
        f"PozaKor={kpi['threshold_violation_pct']:.1f}% | MaxXY={kpi['max_err_xy_m']:.3f}m | "
        f"TV={kpi['control_tv_rad_s_per_s']:.1f} | Sat={kpi['motor_saturation_pct']:.1f}% | "
        f"Crash={kpi['crashed']}"
    )


# ==============================================================================
# 6. GŁÓWNA PĘTLA KAMPANII (CYKL 0 BASELINE + 10 CYKLI STROJENIA)
# ==============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(OUTPUT_DIR, f"kampania_{ts}.json")
    csv_path = os.path.join(OUTPUT_DIR, f"historia_{ts}.csv")
    yaml_path = os.path.join(OUTPUT_DIR, f"wybrane_nastawy_{ts}.yaml")

    print(f"=== KAMPANIA STROJENIA PID Z ROZUMOWANIEM ({MODEL_NAME}, think=True) ===")
    all_initial_params = fetch_all_pid_params()
    initial_tunable = {k: float(all_initial_params[k]) for k in TUNABLE_PARAMS}
    print(f"Początkowe nastawy z /regulator_node: {initial_tunable}")

    records = []

    # ---------------- CYKL 0: BASELINE ----------------
    baseline_kpi = run_single_trial(0, initial_tunable, reset_state=False)
    records.append({
        "trial_id": 0,
        "base_trial_id": None,
        "pid_params": initial_tunable,
        "applied_pcts": {},
        "kpi": baseline_kpi,
        "llm_decision": None,
        "raw_thinking": None,
    })
    print_kpi_line(0, baseline_kpi)

    need_reset = bool(baseline_kpi.get("crashed", False))
    ai_best_trial_id = 0

    # ---------------- CYKLE 1..10 ----------------
    for cycle in range(1, NUM_TUNING_CYCLES + 1):
        if need_reset:
            print("\n!!! Poprzedni cykl zakończył się CRASH-em.")
            input("Zresetuj symulację w Gazebo (kliknij Play) i wciśnij ENTER...")

        print(f"\n================ CYKL {cycle}/{NUM_TUNING_CYCLES} (MYŚLENIE AI...) ================")
        llm_decision, raw_thinking, diag_data = ask_llm_with_thinking(records, cycle, NUM_TUNING_CYCLES)

        tok_s = diag_data.get("eval_count", 0) / max(1e-9, diag_data.get("eval_duration", 1) / 1e9)
        eval_cnt = diag_data.get("eval_count", 0)

        if raw_thinking:
            preview = raw_thinking.strip()
            print(f"[WEWNĘTRZNE MYŚLENIE ({len(preview)} znaków, {eval_cnt} tok @ {tok_s:.1f} tok/s)]:")
            print(preview[:700] + ("...\n(pełna treść zapisana w JSON)" if len(preview) > 700 else ""))

        print(f"\n[ANALIZA KPI]:     {llm_decision['analiza_kpi_osobno']}")
        print(f"[WNIOSKI]:         {llm_decision['wnioski_z_historii']}")
        print(f"[PLAN KOREKTY]:    {llm_decision['plan_korekty']}")

        # Walidacja numeru cyklu bazowego (gdyby model podał nieistniejący lub crashed)
        valid_ids = {r["trial_id"]: r for r in records}
        req_best = int(llm_decision.get("najlepszy_cykl_dotychczas", ai_best_trial_id))
        if req_best in valid_ids and not valid_ids[req_best]["kpi"].get("crashed", False):
            ai_best_trial_id = req_best

        base_id = int(llm_decision.get("baza_cykl_nr", records[-1]["trial_id"]))
        if base_id not in valid_ids or valid_ids[base_id]["kpi"].get("crashed", False):
            base_id = ai_best_trial_id

        base_params = valid_ids[base_id]["pid_params"]
        next_params, applied_pcts = apply_percent_changes(base_params, llm_decision)

        changes_str = ", ".join(
            f"{k}: {base_params[k]} -> {next_params[k]} ({applied_pcts[k]:+.1f}%)"
            for k in TUNABLE_PARAMS
            if abs(applied_pcts[k]) > 0.0
        ) or "brak zmian (0%)"
        print(f"[BAZA=Cykl #{base_id} | Najlepszy wg AI=Cykl #{ai_best_trial_id}] Zmiany: {changes_str}")

        kpi = run_single_trial(cycle, next_params, reset_state=need_reset)
        need_reset = bool(kpi.get("crashed", False))

        records.append({
            "trial_id": cycle,
            "base_trial_id": base_id,
            "pid_params": next_params,
            "applied_pcts": applied_pcts,
            "kpi": kpi,
            "llm_decision": llm_decision,
            "raw_thinking": raw_thinking,
        })
        print_kpi_line(cycle, kpi)

        # Trwały zapis przyrostowy po każdym cyklu (JSON + CSV)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "model": MODEL_NAME,
                "think_enabled": True,
                "trajectory": TRAJECTORY_CONFIG,
                "ai_selected_best_trial_id": ai_best_trial_id,
                "records": records,
            }, f, indent=2, ensure_ascii=False)
        save_history_csv(csv_path, records)

    # ---------------- PODSUMOWANIE I ZAPIS GOTOWEGO PLIKU YAML ----------------
    print("\n==================== PODSUMOWANIE KAMPANII (WSZYSTKIE CYKLE) ====================")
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

    best_rec = next(r for r in records if r["trial_id"] == ai_best_trial_id)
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
    print(f"Zapisane pliki kampanii:")
    print(f"  - Pełny log + łańcuch myślenia (JSON): {os.path.abspath(json_path)}")
    print(f"  - Tabela ciągów nastaw i KPI (CSV):    {os.path.abspath(csv_path)}")
    print(f"  - Gotowe parametry ROS 2 (YAML):       {os.path.abspath(yaml_path)}")
    print(f"    (wczytanie później: ros2 param load /regulator_node {yaml_path})")


if __name__ == "__main__":
    main()
