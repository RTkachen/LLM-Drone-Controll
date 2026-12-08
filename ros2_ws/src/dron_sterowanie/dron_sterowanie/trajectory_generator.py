import json
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String


def quaternion_from_yaw(yaw: float):
    """Tworzy kwaternion czystego obrotu wokół osi Z (roll=0, pitch=0)."""
    half = 0.5 * yaw
    return 0.0, 0.0, math.sin(half), math.cos(half)


class TrajectoryGeneratorNode(Node):
    """
    Generator dużych, płynnych trajektorii 3D z orientacją dziobu wzdłuż wektora prędkości.
    Publikuje:
      - /drone/trajectory_setpoint (geometry_msgs/msg/PoseStamped)
      - /drone/trajectory_active   (std_msgs/msg/Bool)
      - /drone/trajectory_meta     (std_msgs/msg/String - JSON z typem i parametrami trajektorii)
    """
    def __init__(self):
        super().__init__('trajectory_generator_node')

        self.declare_parameters(
            namespace='',
            parameters=[
                # ==================== [NOWE: DUŻA SKALA TRAJEKTORII I PŁYNNY YAW] ====================
                ('traj_type', 'figure8'),      # 'figure8' | 'circle' | 'helix'
                ('radius', 8.0),               # promień / połowa długości trasy [m] (rozpiętość 16 m)
                ('altitude', 4.0),             # wysokość bazowa lotu [m]
                ('z_amp', 1.0),                # amplituda wahań wysokości w ósemce [m] (lot 3..5 m)
                ('helix_climb_rate', 0.10),    # tempo wznoszenia w spirali 'helix' [m/s]
                ('omega', 0.14),               # prędkość kątowa [rad/s] (~1.6 m/s lotu, max ~23 deg/s obrotu)
                ('takeoff_sec', 8.0),          # czas na wzniesienie na 4 m i ustabilizowanie dziobu
                ('duration_sec', 45.0),        # czas trwania lotu (~1 pełna pętla przy omega=0.14)
                ('rate_hz', 50.0),             # częstotliwość publikacji setpointu [Hz]
                ('look_ahead_yaw', True),      # True = dziób patrzy wzdłuż wektora prędkości
                # ===================================================================================
            ]
        )

        self.traj_type = str(self.get_parameter('traj_type').value).lower()
        self.radius = float(self.get_parameter('radius').value)
        self.altitude = float(self.get_parameter('altitude').value)
        self.z_amp = float(self.get_parameter('z_amp').value)
        self.helix_climb_rate = float(self.get_parameter('helix_climb_rate').value)
        self.omega = float(self.get_parameter('omega').value)
        self.takeoff_sec = float(self.get_parameter('takeoff_sec').value)
        self.duration_sec = float(self.get_parameter('duration_sec').value)
        self.rate_hz = float(self.get_parameter('rate_hz').value)
        self.look_ahead_yaw = bool(self.get_parameter('look_ahead_yaw').value)

        self.setpoint_pub = self.create_publisher(PoseStamped, '/drone/trajectory_setpoint', 10)
        self.active_pub = self.create_publisher(Bool, '/drone/trajectory_active', 10)
        # ==================== [NOWE: PUBLISHER METADANYCH TRAJEKTORII] ====================
        self.meta_pub = self.create_publisher(String, '/drone/trajectory_meta', 10)
        self.meta_payload = json.dumps({
            'traj_type': self.traj_type,
            'radius_m': self.radius,
            'altitude_m': self.altitude,
            'z_amp_m': self.z_amp if self.traj_type == 'figure8' else 0.0,
            'helix_climb_rate_m_s': self.helix_climb_rate if self.traj_type == 'helix' else 0.0,
            'omega_rad_s': self.omega,
            'planned_duration_sec': self.duration_sec,
            'takeoff_sec': self.takeoff_sec,
            'look_ahead_yaw': self.look_ahead_yaw,
        }, ensure_ascii=False)
        self.tick_count = 0
        # ==================================================================================

        self.start_time = None
        self.phase = 'INIT'
        self.last_valid_yaw = 0.0
        self.final_pose = None

        self.timer = self.create_timer(1.0 / self.rate_hz, self.timer_callback)
        self.get_logger().info(
            f'Generator trajektorii uruchomiony: typ={self.traj_type}, R={self.radius}m, '
            f'Z={self.altitude}m, omega={self.omega} rad/s, start={self.takeoff_sec}s, lot={self.duration_sec}s'
        )

    def _publish_meta(self):
        meta_msg = String()
        meta_msg.data = self.meta_payload
        self.meta_pub.publish(meta_msg)

    def _evaluate_trajectory(self, t: float):
        """
        Zwraca (x, y, z, yaw) dla czasu trajektorii t >= 0.
        Wszystkie trajektorie startują z (0, 0, altitude), co eliminuje skok poziomy po starcie.
        """
        w = self.omega
        R = self.radius

        if self.traj_type == 'circle':
            # Duży okrąg styczny do (0, 0) o środku w (-R, 0)
            x = R * (math.cos(w * t) - 1.0)
            y = R * math.sin(w * t)
            z = self.altitude
            vx = -R * w * math.sin(w * t)
            vy = R * w * math.cos(w * t)

        elif self.traj_type == 'figure8':
            # 'figure8' (duża ósemka Lissajous z falą w osi Z)
            x = R * math.sin(w * t)
            y = 0.5 * R * math.sin(2.0 * w * t)
            z = self.altitude + self.z_amp * math.sin(w * t)
            vx = R * w * math.cos(w * t)
            vy = R * w * math.cos(2.0 * w * t)

        else:
            # Duża spirala wznosząca
            x = R * (math.cos(w * t) - 1.0)
            y = R * math.sin(w * t)
            z = self.altitude + self.helix_climb_rate * t
            vx = -R * w * math.sin(w * t)
            vy = R * w * math.cos(w * t)

        if self.look_ahead_yaw and math.hypot(vx, vy) > 0.05:
            yaw = math.atan2(vy, vx)
            self.last_valid_yaw = yaw
        else:
            yaw = self.last_valid_yaw

        return x, y, z, yaw

    def timer_callback(self):
        now = self.get_clock().now()
        if self.start_time is None:
            self.start_time = now

        elapsed = (now - self.start_time).nanoseconds / 1e9
        if elapsed < 0.0:
            self.start_time = now
            elapsed = 0.0
            self.phase = 'INIT'
            self.final_pose = None

        active_msg = Bool()

        # FAZA 1: Wznoszenie i stabilizacja w punkcie startowym (t = 0)
        if elapsed < self.takeoff_sec:
            if self.phase != 'TAKEOFF':
                self.phase = 'TAKEOFF'
                self._publish_meta()
                self.get_logger().info(
                    f'FAZA 1/3 [TAKEOFF]: ustawianie drona w punkcie startowym ({self.takeoff_sec:.1f}s)...'
                )
            x, y, z, yaw = self._evaluate_trajectory(0.0)
            active_msg.data = False

        # FAZA 2: Aktywne śledzenie trajektorii (pomiar KPI włączony)
        elif elapsed < self.takeoff_sec + self.duration_sec:
            if self.phase != 'TRACKING':
                self.phase = 'TRACKING'
                self._publish_meta()
                self.get_logger().info(f'FAZA 2/3 [TRACKING]: start trajektorii "{self.traj_type}" i pomiaru KPI!')
            t_traj = elapsed - self.takeoff_sec
            x, y, z, yaw = self._evaluate_trajectory(t_traj)
            self.final_pose = (x, y, z, yaw)
            active_msg.data = True

        # FAZA 3: Zakończenie lotu i zawis końcowy
        else:
            if self.phase != 'DONE':
                self.phase = 'DONE'
                self.get_logger().info('FAZA 3/3 [DONE]: trajektoria ukończona, utrzymywanie punktu końcowego.')
            if self.final_pose is None:
                self.final_pose = self._evaluate_trajectory(self.duration_sec)
            x, y, z, yaw = self.final_pose
            active_msg.data = False

        # Okresowe odświeżanie metadanych (2 Hz), aby KPI zawsze je odebrał niezależnie od kolejności startu
        self.tick_count += 1
        if self.tick_count % 25 == 0:
            self._publish_meta()

        pose_msg = PoseStamped()
        pose_msg.header.stamp = now.to_msg()
        pose_msg.header.frame_id = 'world'
        pose_msg.pose.position.x = float(x)
        pose_msg.pose.position.y = float(y)
        pose_msg.pose.position.z = float(z)
        qx, qy, qz, qw = quaternion_from_yaw(yaw)
        pose_msg.pose.orientation.x = qx
        pose_msg.pose.orientation.y = qy
        pose_msg.pose.orientation.z = qz
        pose_msg.pose.orientation.w = qw

        self.setpoint_pub.publish(pose_msg)
        self.active_pub.publish(active_msg)


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryGeneratorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
