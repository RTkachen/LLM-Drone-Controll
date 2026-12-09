import http.server
import json
import math
import shutil
import subprocess
import threading
import time
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
from rcl_interfaces.srv import GetParameters, SetParameters


PID_PARAM_NAMES = [
    'kp_xy', 'ki_xy', 'kd_xy',
    'kp_z', 'ki_z', 'kd_z',
    'kp_yaw_angle',
    'kp_rp', 'ki_rp', 'kd_rp',
    'kp_yaw', 'ki_yaw', 'kd_yaw',
]

# Spójny z kpi_evaluator.py próg faktycznej wywrotki (> 80 deg)
FLIP_THRESHOLD_RAD = 1.40


def euler_roll_pitch_from_q(x: float, y: float, z: float, w: float):
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    return roll, pitch


class MostAINode(Node):
    def __init__(self):
        super().__init__('most_ai_node')
        sim_mode = self.get_parameter('use_sim_time').value
        self.get_logger().info(f'Most AI [KPI & Auto-Recovery Bridge] uruchomiony (use_sim_time={sim_mode}).')

        self.set_param_client = self.create_client(SetParameters, '/regulator_node/set_parameters')
        self.get_param_client = self.create_client(GetParameters, '/regulator_node/get_parameters')

        while not self.set_param_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Oczekiwanie na /regulator_node/set_parameters...')
        while not self.get_param_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Oczekiwanie na /regulator_node/get_parameters...')

        self.traj_cmd_pub = self.create_publisher(String, '/drone/trajectory_cmd', 10)
        self.odom_sub = self.create_subscription(Odometry, '/model/X3/odometry', self.odom_callback, 10)
        self.kpi_sub = self.create_subscription(String, '/drone/kpi_report', self.kpi_callback, 10)
        self.phase_sub = self.create_subscription(String, '/drone/trajectory_phase', self.phase_callback, 10)

        self.lock = threading.Lock()
        self.current_pos = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        self.current_speed = 0.0
        self.current_phase = 'IDLE'
        self.trial_status = 'idle'  # idle | running | finished
        self.current_trial_id = 0
        self.trial_start_sim_sec = None
        self.abort_trigger_sim_sec = None
        self.last_kpi_report = None
        self.last_applied_params = {}
        self.abort_sent = False

        # Cache dla automatycznego stawiania drona w Gazebo (set_pose)
        self._gz_cli = None
        self._set_pose_service = None
        self._gz_entity_name = None

        self.get_logger().info('Most AI gotowy na porcie 5000 (auto-recovery włączone).')

    def _sim_now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def odom_callback(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll, pitch = euler_roll_pitch_from_q(q.x, q.y, q.z, q.w)

        self.current_pos = {
            'x': round(float(p.x), 2),
            'y': round(float(p.y), 2),
            'z': round(float(p.z), 2),
        }
        lin = msg.twist.twist.linear
        ang = msg.twist.twist.angular
        self.current_speed = (
            math.sqrt(lin.x * lin.x + lin.y * lin.y + lin.z * lin.z)
            + math.sqrt(ang.x * ang.x + ang.y * ang.y + ang.z * ang.z)
        )
        # ==================== [NOWE: DETEKCJA WYWROTKI > 80 DEG W TRACKING I TAKEOFF] ====================
        now_sim = self._sim_now_sec()
        flipped = abs(roll) > FLIP_THRESHOLD_RAD or abs(pitch) > FLIP_THRESHOLD_RAD

        if self.trial_status == 'running' and not self.abort_sent:
            if self.current_phase == 'TRACKING':
                if flipped and self.abort_trigger_sim_sec is None:
                    self.abort_trigger_sim_sec = now_sim
                    self.get_logger().warning(
                        f'Wykryto wywrotkę (>80 deg: R={math.degrees(roll):.0f}, P={math.degrees(pitch):.0f}) '
                        '-> przerwanie próby za 0.2s czasu symulacji.'
                    )
                if self.abort_trigger_sim_sec is not None and (now_sim - self.abort_trigger_sim_sec) >= 0.2:
                    self.abort_sent = True
                    self.publish_traj_cmd({'cmd': 'stop'})
                    self.set_parameters_async({'reset_state': True})

            elif self.current_phase == 'TAKEOFF' and flipped:
                # Dron wywrócił się jeszcze zanim zaczęła się trajektoria -> wyślij syntetyczny raport crasha
                self.abort_sent = True
                self.get_logger().warning('Wykryto wywrotkę już w fazie TAKEOFF -> natychmiastowe przerwanie.')
                self.publish_traj_cmd({'cmd': 'stop'})
                self.set_parameters_async({'reset_state': True})
                with self.lock:
                    self.last_kpi_report = {
                        'duration_sec': 0.0,
                        'samples': 0,
                        'iae_pos_m_s': 0.0,
                        'rmse_pos_m': 0.0,
                        'rmse_xy_m': 0.0,
                        'rmse_z_m': 0.0,
                        'iae_yaw_rad_s': 0.0,
                        'max_err_yaw_rad': 0.0,
                        'threshold_violation_pct': 100.0,
                        'overshoot_excess_m_s': 0.0,
                        'max_err_pos_m': 0.0,
                        'max_err_xy_m': 0.0,
                        'max_err_z_m': 0.0,
                        'control_tv_rad_s_per_s': 0.0,
                        'motor_saturation_pct': 0.0,
                        'completion_pct': 0.0,
                        'crashed': True,
                        'crash_time_sec': 0.0,
                        'crash_reason': f'wywrotka_w_takeoff(roll={math.degrees(roll):.0f}deg,pitch={math.degrees(pitch):.0f}deg)',
                    }
                    self.trial_status = 'finished'
        # =================================================================================================

    def phase_callback(self, msg: String):
        self.current_phase = msg.data

    def kpi_callback(self, msg: String):
        try:
            report = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().error('Odebrano niepoprawny JSON na /drone/kpi_report.')
            return

        # ==================== [NOWE: ROZBROJENIE SILNIKÓW PO KAŻDYM CYKLU] ====================
        with self.lock:
            self.last_kpi_report = report
            if self.trial_status == 'running':
                self.trial_status = 'finished'
                self.publish_traj_cmd({'cmd': 'stop'})
                self.set_parameters_async({'armed': False, 'reset_state': True})
        # ======================================================================================

        self.get_logger().info(
            f'Odebrano raport KPI (próba #{self.current_trial_id}): '
            f'RMSE_XY={report.get("rmse_xy_m")}m, RMSE_Z={report.get("rmse_z_m")}m, '
            f'Ukończono={report.get("completion_pct")}%, Crashed={report.get("crashed")}'
        )

    # ==================== [NOWE: AUTOMATYCZNE STAWIANIE DRONA W GAZEBO BEZ RESETU /CLOCK] ====================
    def _discover_gazebo_services(self):
        cli = shutil.which('gz') or shutil.which('ign')
        if not cli:
            raise RuntimeError('Nie znaleziono narzędzia `gz` ani `ign` w PATH.')

        proc = subprocess.run([cli, 'service', '-l'], capture_output=True, text=True, timeout=5)
        control_srv = None
        set_pose_srv = None
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s.startswith('/world/') and s.endswith('/control'):
                control_srv = s
            elif s.startswith('/world/') and s.endswith('/set_pose'):
                set_pose_srv = s

        self.get_logger().info(
            f'Wykryte serwisy Gazebo ({cli}): control={control_srv}, set_pose={set_pose_srv}'
        )
        return cli, control_srv, set_pose_srv

    def _call_reset_models_only(self, cli: str, control_srv: str) -> bool:
        """Resetuje pozycje, orientacje i WSZYSTKIE prędkości modeli bez cofania zegara /clock."""
        msg_prefix = 'gz.msgs' if cli.endswith('gz') else 'ignition.msgs'
        cmd = [
            cli, 'service', '-s', control_srv,
            '--reqtype', f'{msg_prefix}.WorldControl',
            '--reptype', f'{msg_prefix}.Boolean',
            '--timeout', '3000',
            '--req', 'reset: {model_only: true}',
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
        ok = (proc.returncode == 0 and 'true' in proc.stdout.lower())
        if not ok:
            self.get_logger().warning(
                f'model_only nie powiodło się (rc={proc.returncode}): '
                f'stdout={proc.stdout.strip()!r}, stderr={proc.stderr.strip()!r}'
            )
        return ok

    def _call_set_pose(self, cli: str, service: str, entity_name: str, z: float = 0.10) -> bool:
        """Fallback: przestawia wskazany model do pionu w (0, 0, z)."""
        msg_prefix = 'gz.msgs' if cli.endswith('gz') else 'ignition.msgs'
        req = (
            f'name: "{entity_name}", '
            f'position: {{x: 0.0, y: 0.0, z: {z}}}, '
            f'orientation: {{x: 0.0, y: 0.0, z: 0.0, w: 1.0}}'
        )
        cmd = [
            cli, 'service', '-s', service,
            '--reqtype', f'{msg_prefix}.Pose',
            '--reptype', f'{msg_prefix}.Boolean',
            '--timeout', '3000',
            '--req', req,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
        ok = (proc.returncode == 0 and 'true' in proc.stdout.lower())
        if not ok:
            self.get_logger().warning(
                f'set_pose({entity_name}) nie powiodło się (rc={proc.returncode}): '
                f'stdout={proc.stdout.strip()!r}, stderr={proc.stderr.strip()!r}'
            )
        return ok

    def recover_drone_in_gazebo(self) -> dict:
        """Wyłącza silniki, stawia X3 na punkcie startowym przez set_pose i czeka na bezruch."""
        self.get_logger().info('RESET CYKLU: DISARM + ustawianie X3 na punkcie startowym...')
        self.publish_traj_cmd({'cmd': 'stop'})
        try:
            self.set_parameters_sync({'armed': False, 'reset_state': True})
        except Exception as e:
            self.get_logger().warning(f'RESET CYKLU disarm warn: {e}')

        time.sleep(0.3)

        cli, _, set_pose_srv = self._discover_gazebo_services()
        if not set_pose_srv:
            return {'status': 'failed', 'error': 'Nie znaleziono serwisu /world/.../set_pose.'}

        entity = self._gz_entity_name or 'X3'
        if not self._call_set_pose(cli, set_pose_srv, entity, z=0.08):
            return {'status': 'failed', 'error': f'set_pose odrzuciło encję {entity}.'}
        self._gz_entity_name = entity

        # Wygaszenie resztkowej prędkości na ziemi (max 2.5 s)
        t0 = time.time()
        re_posed = False
        while time.time() - t0 < 2.5:
            time.sleep(0.2)
            if self.current_speed < 0.05:
                break
            if not re_posed and (time.time() - t0) > 0.6:
                self._call_set_pose(cli, set_pose_srv, entity, z=0.06)
                re_posed = True

        try:
            self.set_parameters_sync({'armed': False, 'reset_state': True})
        except Exception:
            pass

        self.get_logger().info(
            f'RESET CYKLU OK (set_pose: {entity}, prędkość końcowa={self.current_speed:.3f}).'
        )
        return {'status': 'ok', 'method': 'set_pose', 'entity': entity}
    # =========================================================================================================

    def publish_traj_cmd(self, payload: dict):
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.traj_cmd_pub.publish(msg)

    def _build_set_params_request(self, param_dict: dict) -> SetParameters.Request:
        req = SetParameters.Request()
        for name, val in param_dict.items():
            p = Parameter()
            p.name = name
            val_msg = ParameterValue()
            if isinstance(val, bool):
                val_msg.type = ParameterType.PARAMETER_BOOL
                val_msg.bool_value = val
            elif isinstance(val, (int, float)):
                val_msg.type = ParameterType.PARAMETER_DOUBLE
                val_msg.double_value = float(val)
            elif isinstance(val, str):
                val_msg.type = ParameterType.PARAMETER_STRING
                val_msg.string_value = val
            else:
                continue
            p.value = val_msg
            req.parameters.append(p)
        return req

    def set_parameters_async(self, param_dict: dict):
        self.set_param_client.call_async(self._build_set_params_request(param_dict))

    def get_parameters_sync(self, names: list, timeout: float = 3.0) -> dict:
        req = GetParameters.Request()
        req.names = names
        done = threading.Event()
        result_holder = {}
        future = self.get_param_client.call_async(req)

        def _on_done(fut):
            try:
                result_holder['res'] = fut.result()
            except Exception as exc:
                result_holder['err'] = exc
            finally:
                done.set()

        future.add_done_callback(_on_done)
        if not done.wait(timeout=timeout):
            raise TimeoutError('Timeout na /regulator_node/get_parameters')
        if 'err' in result_holder:
            raise result_holder['err']

        out = {}
        for name, val in zip(names, result_holder['res'].values):
            if val.type == ParameterType.PARAMETER_DOUBLE:
                out[name] = round(float(val.double_value), 5)
            elif val.type == ParameterType.PARAMETER_INTEGER:
                out[name] = int(val.integer_value)
            elif val.type == ParameterType.PARAMETER_BOOL:
                out[name] = bool(val.bool_value)
            elif val.type == ParameterType.PARAMETER_STRING:
                out[name] = val.string_value
        return out

    def set_parameters_sync(self, param_dict: dict, timeout: float = 3.0) -> bool:
        req = self._build_set_params_request(param_dict)
        done = threading.Event()
        result_holder = {}
        future = self.set_param_client.call_async(req)

        def _on_done(fut):
            try:
                result_holder['res'] = fut.result()
            except Exception as exc:
                result_holder['err'] = exc
            finally:
                done.set()

        future.add_done_callback(_on_done)
        if not done.wait(timeout=timeout):
            raise TimeoutError('Timeout na /regulator_node/set_parameters')
        if 'err' in result_holder:
            raise result_holder['err']

        return all(r.successful for r in result_holder['res'].results)

    # 4. Podmień metodę start_trial (zawsze reset stanu -> wgranie PID -> uzbrojenie -> start):
    def start_trial(self, data: dict) -> dict:
        pid_params = data.get('pid_params', {})
        traj_cfg = data.get('trajectory', {})

        now_sim = self._sim_now_sec()
        with self.lock:
            self.current_trial_id = int(data.get('trial_id', self.current_trial_id + 1))
            self.trial_status = 'running'
            self.last_kpi_report = None
            self.trial_start_sim_sec = now_sim
            self.abort_trigger_sim_sec = None
            self.abort_sent = False

        # Zawsze czyścimy całki, wgrywamy nastawy PID i dopiero wtedy uzbrajamy silniki
        self.set_parameters_sync({'reset_state': True})
        if pid_params:
            self.set_parameters_sync(pid_params)
            self.last_applied_params = dict(pid_params)
            self.get_logger().info(f'Próba #{self.current_trial_id} (t_sim={now_sim:.1f}s) -> PID: {pid_params}')

        self.set_parameters_sync({'armed': True})

        cmd_payload = {'cmd': 'start'}
        cmd_payload.update(traj_cfg)
        self.publish_traj_cmd(cmd_payload)

        return {
            'status': 'started',
            'trial_id': self.current_trial_id,
            'sim_time_sec': round(now_sim, 2),
            'applied_params': self.last_applied_params,
        }

    def get_trial_result(self) -> dict:
        now_sim = self._sim_now_sec()
        with self.lock:
            elapsed_sim = 0.0
            if self.trial_start_sim_sec is not None:
                elapsed_sim = max(0.0, now_sim - self.trial_start_sim_sec)
            return {
                'status': self.trial_status,
                'trial_id': self.current_trial_id,
                'phase': self.current_phase,
                'position': self.current_pos,
                'sim_time_sec': round(now_sim, 2),
                'elapsed_sim_sec': round(elapsed_sim, 1),
                'kpi_report': self.last_kpi_report,
            }


class HttpServerHandler(http.server.BaseHTTPRequestHandler):
    ros_node: MostAINode = None

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path == '/state':
                self._send_json(200, {
                    'position': self.ros_node.current_pos,
                    'phase': self.ros_node.current_phase,
                    'trial_status': self.ros_node.trial_status,
                    'sim_time_sec': round(self.ros_node._sim_now_sec(), 2),
                })
            elif self.path == '/params':
                params = self.ros_node.get_parameters_sync(PID_PARAM_NAMES)
                self._send_json(200, params)
            elif self.path == '/trial_result':
                self._send_json(200, self.ros_node.get_trial_result())
            else:
                self._send_json(404, {'error': f'Nieznany endpoint: {self.path}'})
        except Exception as e:
            self._send_json(500, {'error': str(e)})

    def do_POST(self):
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length) if content_length > 0 else b'{}'
        try:
            data = json.loads(body.decode('utf-8')) if body else {}
            if self.path == '/run_trial':
                resp = self.ros_node.start_trial(data)
                self._send_json(200, resp)
            elif self.path == '/set_params':
                ok = self.ros_node.set_parameters_sync(data)
                self._send_json(200, {'status': 'ok' if ok else 'rejected', 'params': data})
            elif self.path == '/stop':
                self.ros_node.publish_traj_cmd({'cmd': 'stop'})
                self.ros_node.set_parameters_sync({'reset_state': True})
                self._send_json(200, {'status': 'stopped'})
            # ==================== [NOWE: ENDPOINT AUTO-RECOVERY] ====================
            elif self.path == '/recover':
                resp = self.ros_node.recover_drone_in_gazebo()
                code = 200 if resp.get('status') == 'ok' else 500
                self._send_json(code, resp)
            # ========================================================================
            else:
                self._send_json(404, {'error': f'Nieznany endpoint: {self.path}'})
        except Exception as e:
            self._send_json(400, {'error': str(e)})

    def log_message(self, format, *args):
        return


def start_http_server(node: MostAINode):
    HttpServerHandler.ros_node = node
    server = http.server.ThreadingHTTPServer(('0.0.0.0', 5000), HttpServerHandler)
    server.serve_forever()


def main(args=None):
    rclpy.init(args=args)
    node = MostAINode()
    threading.Thread(target=start_http_server, args=(node,), daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
