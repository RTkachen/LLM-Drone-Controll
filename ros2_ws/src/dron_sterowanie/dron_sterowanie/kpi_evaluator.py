import datetime
import json
import math
import os
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from actuator_msgs.msg import Actuators
from std_msgs.msg import Bool, String
from nav_msgs.msg import Odometry, Path

from dron_sterowanie.math_utils import euler_from_quaternion


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class KpiEvaluatorNode(Node):
    """
    Niezależny węzeł oceny jakości śledzenia trajektorii (7 wskaźników KPI + metadane trajektorii).
    Zapisuje pełny raport JSON do katalogu `output_dir`:
      - plik z datą i nazwą trajektorii (archiwum kolejnych prób)
      - plik `kpi_report.json` (zawsze najnowszy wynik)
    """
    def __init__(self):
        super().__init__('kpi_evaluator_node')

        self.declare_parameters(
            namespace='',
            parameters=[
                ('threshold_xy', 0.25),          # próg korytarza w osiach X, Y [m]
                ('threshold_z', 0.20),           # próg w osi Z [m]
                ('sat_threshold', 795.0),        # próg uznania saturacji silnika [rad/s]
                ('crash_tilt_rad', 1.05),        # przechył > 60 deg uznawany za rozbicie [rad]
                # ==================== [NOWE: WIĘKSZY LIMIT ODLOTU + DEDYKOWANY KATALOG] ====================
                ('crash_dist_m', 5.0),           # dopasowane do dużych trajektorii (R=8 m)
                ('output_dir', 'kpi_reports'),   # katalog zapisu raportów względem CWD
                # ===========================================================================================
            ]
        )

        self.threshold_xy = float(self.get_parameter('threshold_xy').value)
        self.threshold_z = float(self.get_parameter('threshold_z').value)
        self.sat_threshold = float(self.get_parameter('sat_threshold').value)
        self.crash_tilt_rad = float(self.get_parameter('crash_tilt_rad').value)
        self.crash_dist_m = float(self.get_parameter('crash_dist_m').value)
        self.output_dir = str(self.get_parameter('output_dir').value)

        self.is_recording = False
        self.last_setpoint = None
        self.last_motor_speeds = None
        # ==================== [NOWE: PRZECHOWYWANIE METADANYCH TRAJEKTORII] ====================
        self.trajectory_meta = {'traj_type': 'unknown'}
        # =======================================================================================
        self._reset_metrics()

        self.create_subscription(Bool, '/drone/trajectory_active', self.active_callback, 10)
        # ==================== [NOWE: SUBSKRYPCJA METADANYCH TRAJEKTORII] ====================
        self.create_subscription(String, '/drone/trajectory_meta', self.meta_callback, 10)
        # ====================================================================================
        self.create_subscription(PoseStamped, '/drone/trajectory_setpoint', self.setpoint_callback, 10)
        self.create_subscription(Odometry, '/model/X3/odometry', self.odom_callback, 10)
        self.create_subscription(Actuators, '/X3/command/motor_speed', self.motor_callback, 10)

        self.report_pub = self.create_publisher(String, '/drone/kpi_report', 10)
        self.ref_path_pub = self.create_publisher(Path, '/drone/path_reference', 10)
        self.act_path_pub = self.create_publisher(Path, '/drone/path_actual', 10)
        self.act_pose_pub = self.create_publisher(PoseStamped, '/drone/pose_actual', 10)
        self.get_logger().info(
            f'Kalkulator KPI gotowy. Katalog zapisu: {os.path.abspath(self.output_dir)}'
        )

    def _reset_metrics(self):
        self.last_odom_time = None
        self.total_time = 0.0
        self.sample_count = 0

        self.iae_pos = 0.0
        self.sum_sq_pos = 0.0
        self.sum_sq_xy = 0.0
        self.sum_sq_z = 0.0

        self.iae_yaw = 0.0
        self.max_err_yaw = 0.0

        self.violation_time = 0.0
        self.overshoot_excess = 0.0

        self.max_err_pos = 0.0
        self.max_err_xy = 0.0
        self.max_err_z = 0.0

        self.prev_motor_speeds = None
        self.control_tv_sum = 0.0
        self.sat_time = 0.0

        self.crashed = False
        self.crash_reason = 'none'

        self.ref_path = Path()
        self.ref_path.header.frame_id = 'world'
        self.act_path = Path()
        self.act_path.header.frame_id = 'world'
        self.path_decimation = 0

    # ==================== [NOWE: ODBIÓR METADANYCH TRAJEKTORII] ====================
    def meta_callback(self, msg: String):
        try:
            self.trajectory_meta = json.loads(msg.data)
        except json.JSONDecodeError:
            pass
    # ===============================================================================

    def active_callback(self, msg: Bool):
        active = bool(msg.data)
        if active and not self.is_recording:
            self._reset_metrics()
            self.is_recording = True
            traj_name = self.trajectory_meta.get('traj_type', 'unknown')
            self.get_logger().info(f'>>> START rejestracji KPI dla trajektorii: "{traj_name}"...')
        elif not active and self.is_recording:
            self.is_recording = False
            self._finalize_and_publish()

    def setpoint_callback(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        _, _, yaw_d = euler_from_quaternion(q.x, q.y, q.z, q.w)
        self.last_setpoint = (float(p.x), float(p.y), float(p.z), float(yaw_d))

    def motor_callback(self, msg: Actuators):
        speeds = list(msg.velocity)
        if len(speeds) < 4:
            return
        self.last_motor_speeds = speeds

        if self.is_recording:
            if self.prev_motor_speeds is not None:
                self.control_tv_sum += sum(abs(w - pw) for w, pw in zip(speeds[:4], self.prev_motor_speeds[:4]))
            self.prev_motor_speeds = speeds[:4]

    def odom_callback(self, msg: Odometry):
        now = self.get_clock().now()
        act_pose_msg = PoseStamped()
        act_pose_msg.header.stamp = now.to_msg()
        act_pose_msg.header.frame_id = 'world'
        act_pose_msg.pose = msg.pose.pose
        self.act_pose_pub.publish(act_pose_msg)

        if not self.is_recording or self.last_setpoint is None:
            return

        if self.last_odom_time is None:
            self.last_odom_time = now
            return

        dt = (now - self.last_odom_time).nanoseconds / 1e9
        self.last_odom_time = now
        if dt <= 0.0 or dt > 0.5:
            return

        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll, pitch, yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)

        sp_x, sp_y, sp_z, sp_yaw = self.last_setpoint

        ex = sp_x - pos.x
        ey = sp_y - pos.y
        ez = sp_z - pos.z
        e_xy = math.hypot(ex, ey)
        e_pos = math.sqrt(ex * ex + ey * ey + ez * ez)
        e_yaw = abs(wrap_to_pi(sp_yaw - yaw))

        self.total_time += dt
        self.sample_count += 1

        self.iae_pos += e_pos * dt
        self.sum_sq_pos += e_pos * e_pos
        self.sum_sq_xy += e_xy * e_xy
        self.sum_sq_z += ez * ez

        self.iae_yaw += e_yaw * dt
        if e_yaw > self.max_err_yaw:
            self.max_err_yaw = e_yaw

        if abs(ex) > self.threshold_xy or abs(ey) > self.threshold_xy or abs(ez) > self.threshold_z:
            self.violation_time += dt
            self.overshoot_excess += (
                max(0.0, abs(ex) - self.threshold_xy)
                + max(0.0, abs(ey) - self.threshold_xy)
                + max(0.0, abs(ez) - self.threshold_z)
            ) * dt

        if e_pos > self.max_err_pos:
            self.max_err_pos = e_pos
        if e_xy > self.max_err_xy:
            self.max_err_xy = e_xy
        if abs(ez) > self.max_err_z:
            self.max_err_z = abs(ez)

        if self.last_motor_speeds is not None and max(self.last_motor_speeds[:4]) >= self.sat_threshold:
            self.sat_time += dt

        if not self.crashed:
            if abs(roll) > self.crash_tilt_rad or abs(pitch) > self.crash_tilt_rad:
                self.crashed = True
                self.crash_reason = f'przechyl>{math.degrees(self.crash_tilt_rad):.0f}deg'
            elif e_pos > self.crash_dist_m:
                self.crashed = True
                self.crash_reason = f'odlot>{self.crash_dist_m:.1f}m'
            elif pos.z < 0.25:
                self.crashed = True
                self.crash_reason = 'uderzenie_w_ziemie'

        self.path_decimation += 1
        if self.path_decimation % 5 == 0:
            ref_pose = PoseStamped()
            ref_pose.header.stamp = now.to_msg()
            ref_pose.header.frame_id = 'world'
            ref_pose.pose.position.x = sp_x
            ref_pose.pose.position.y = sp_y
            ref_pose.pose.position.z = sp_z

            self.ref_path.header.stamp = now.to_msg()
            self.ref_path.poses.append(ref_pose)
            self.act_path.header.stamp = now.to_msg()
            self.act_path.poses.append(act_pose_msg)

            self.ref_path_pub.publish(self.ref_path)
            self.act_path_pub.publish(self.act_path)

    def _finalize_and_publish(self):
        if self.sample_count == 0 or self.total_time <= 0.0:
            self.get_logger().warn('Zakończono pomiar KPI, ale nie zebrano żadnych próbek odometrii.')
            return

        now_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        file_ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        traj_name = self.trajectory_meta.get('traj_type', 'unknown')

        report = {
            'timestamp': now_str,
            # ==================== [NOWE: SEKCJA TRAJEKTORII I PROGÓW W JSON] ====================
            'trajectory': self.trajectory_meta,
            'thresholds': {
                'threshold_xy_m': self.threshold_xy,
                'threshold_z_m': self.threshold_z,
                'sat_threshold_rad_s': self.sat_threshold,
            },
            # ====================================================================================
            'duration_sec': round(self.total_time, 2),
            'samples': self.sample_count,
            'iae_pos_m_s': round(self.iae_pos, 4),
            'rmse_pos_m': round(math.sqrt(self.sum_sq_pos / self.sample_count), 4),
            'rmse_xy_m': round(math.sqrt(self.sum_sq_xy / self.sample_count), 4),
            'rmse_z_m': round(math.sqrt(self.sum_sq_z / self.sample_count), 4),
            'iae_yaw_rad_s': round(self.iae_yaw, 4),
            'max_err_yaw_rad': round(self.max_err_yaw, 4),
            'threshold_violation_pct': round(100.0 * self.violation_time / self.total_time, 2),
            'overshoot_excess_m_s': round(self.overshoot_excess, 4),
            'max_err_pos_m': round(self.max_err_pos, 4),
            'max_err_xy_m': round(self.max_err_xy, 4),
            'max_err_z_m': round(self.max_err_z, 4),
            'control_tv_rad_s_per_s': round(self.control_tv_sum / self.total_time, 2),
            'motor_saturation_pct': round(100.0 * self.sat_time / self.total_time, 2),
            'crashed': self.crashed,
            'crash_reason': self.crash_reason,
        }

        report_json = json.dumps(report, indent=2, ensure_ascii=False)

        msg = String()
        msg.data = report_json
        self.report_pub.publish(msg)

        # ==================== [NOWE: ZAPIS ARCHIWALNY + LATEST I PEŁNA ŚCIEŻKA] ====================
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            archive_path = os.path.abspath(os.path.join(self.output_dir, f'kpi_{traj_name}_{file_ts}.json'))
            latest_path = os.path.abspath(os.path.join(self.output_dir, 'kpi_report.json'))
            with open(archive_path, 'w', encoding='utf-8') as f:
                f.write(report_json)
            with open(latest_path, 'w', encoding='utf-8') as f:
                f.write(report_json)
            saved_info = f'Zapisano:\n  - archiwum: {archive_path}\n  - najnowszy: {latest_path}'
        except OSError as e:
            saved_info = f'Błąd zapisu pliku: {e}'
        # ===========================================================================================

        r_val = self.trajectory_meta.get('radius_m', '?')
        w_val = self.trajectory_meta.get('omega_rad_s', '?')
        z_val = self.trajectory_meta.get('altitude_m', '?')

        self.get_logger().info(
            '\n================ RAPORT KPI ================\n'
            f'Trajektoria:           {traj_name} (R={r_val} m, Z={z_val} m, omega={w_val} rad/s)\n'
            f'Czas pomiaru:          {report["duration_sec"]} s ({report["samples"]} próbek)\n'
            f'1. IAE pozycji 3D:     {report["iae_pos_m_s"]} m*s | RMSE 3D: {report["rmse_pos_m"]} m '
            f'(XY: {report["rmse_xy_m"]} m, Z: {report["rmse_z_m"]} m)\n'
            f'2. IAE kąta Yaw:       {report["iae_yaw_rad_s"]} rad*s | Max Yaw: {report["max_err_yaw_rad"]} rad ({math.degrees(self.max_err_yaw):.1f} deg)\n'
            f'3. Poza korytarzem:    {report["threshold_violation_pct"]} % czasu | Nadwyżka: {report["overshoot_excess_m_s"]} m*s\n'
            f'4. Max błąd chwilowy:  {report["max_err_pos_m"]} m (XY: {report["max_err_xy_m"]} m, Z: {report["max_err_z_m"]} m)\n'
            f'5. Szarpnięcia (TV):   {report["control_tv_rad_s_per_s"]} rad/s na sekundę\n'
            f'6. Saturacja silników: {report["motor_saturation_pct"]} % czasu\n'
            f'7. Rozbicie (Crash):   {report["crashed"]} ({report["crash_reason"]})\n'
            f'{saved_info}\n'
            '============================================'
        )


def main(args=None):
    rclpy.init(args=args)
    node = KpiEvaluatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
