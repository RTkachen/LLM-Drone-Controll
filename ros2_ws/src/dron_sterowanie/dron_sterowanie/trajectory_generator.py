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
    Generator dynamicznej trajektorii 3D Lissajous (1:2:3) z obsługą kampanii testowej.
      x(t) = Ax * sin(w * t)
      y(t) = Ay * sin(2 * w * t)
      z(t) = Z0 + Az * sin(3 * w * t)

    Subskrybuje:
      - /drone/trajectory_cmd      (std_msgs/msg/String: "start" | "stop" | JSON)
    Publikuje:
      - /drone/trajectory_setpoint (geometry_msgs/msg/PoseStamped)
      - /drone/trajectory_active   (std_msgs/msg/Bool)
      - /drone/trajectory_meta     (std_msgs/msg/String)
      - /drone/trajectory_phase    (std_msgs/msg/String: IDLE | TAKEOFF | TRACKING | DONE)
    """
    def __init__(self):
        super().__init__('trajectory_generator_node')

        self.declare_parameters(
            namespace='',
            parameters=[
                # ==================== [NOWE: JEDNA AGRESYWNA TRAJEKTORIA LISSAJOUS 3D 1:2:3] ====================
                ('radius_x', 10.0),          # połowa długości w osi X [m] -> rozpiętość 20 m
                ('radius_y', 6.0),           # połowa szerokości w osi Y [m] -> rozpiętość 12 m
                ('altitude', 5.0),           # wysokość bazowa Z0 [m]
                ('z_amp', 2.0),              # amplituda w osi Z [m] -> lot w zakresie 3.0..7.0 m
                ('omega', 0.25),             # prędkość kątowa [rad/s] -> pełna pętla ~25.13 s, Vmax ~4.2 m/s
                ('takeoff_sec', 10.0),        # czas na dojście do (0, 0, 5.0) i ustawienie dziobu
                ('duration_sec', 25.2),      # 1 pełne zamknięte okrążenie
                ('rate_hz', 50.0),           # częstotliwość publikacji setpointu [Hz]
                ('look_ahead_yaw', True),    # dziób patrzy wzdłuż wektora prędkości poziomej
                ('auto_start', False),       # False = czeka na "start" z most_ai; True = rusza od razu
                # ===============================================================================================
            ]
        )

        self.radius_x = float(self.get_parameter('radius_x').value)
        self.radius_y = float(self.get_parameter('radius_y').value)
        self.altitude = float(self.get_parameter('altitude').value)
        self.z_amp = float(self.get_parameter('z_amp').value)
        self.omega = float(self.get_parameter('omega').value)
        self.takeoff_sec = float(self.get_parameter('takeoff_sec').value)
        self.duration_sec = float(self.get_parameter('duration_sec').value)
        self.rate_hz = float(self.get_parameter('rate_hz').value)
        self.look_ahead_yaw = bool(self.get_parameter('look_ahead_yaw').value)
        self.auto_start = bool(self.get_parameter('auto_start').value)

        self.setpoint_pub = self.create_publisher(PoseStamped, '/drone/trajectory_setpoint', 10)
        self.active_pub = self.create_publisher(Bool, '/drone/trajectory_active', 10)
        self.meta_pub = self.create_publisher(String, '/drone/trajectory_meta', 10)
        # ==================== [NOWE: KOMUNIKACJA Z MOST_AI] ====================
        self.phase_pub = self.create_publisher(String, '/drone/trajectory_phase', 10)
        self.cmd_sub = self.create_subscription(String, '/drone/trajectory_cmd', self.cmd_callback, 10)
        # =======================================================================

        self._rebuild_meta_payload()
        self.tick_count = 0
        self.start_time = None
        self.phase = 'IDLE'
        self.running = False
        self.hold_after_done = False
        self.last_valid_yaw = 0.0
        self.final_pose = None

        if self.auto_start:
            self._start_run()
        else:
            self.get_logger().info(
                'Generator Lissajous 3D (1:2:3) w trybie KAMPANII (auto_start=False). '
                'Oczekiwanie na komendę "start" na /drone/trajectory_cmd...'
            )

        self.timer = self.create_timer(1.0 / self.rate_hz, self.timer_callback)

    def _rebuild_meta_payload(self):
        self.meta_payload = json.dumps({
            'traj_type': 'lissajous_3d_123',
            'radius_m': self.radius_x,          # zgodność z logiem w kpi_evaluator.py
            'radius_x_m': self.radius_x,
            'radius_y_m': self.radius_y,
            'altitude_m': self.altitude,
            'z_amp_m': self.z_amp,
            'omega_rad_s': self.omega,
            'planned_duration_sec': self.duration_sec,
            'takeoff_sec': self.takeoff_sec,
            'look_ahead_yaw': self.look_ahead_yaw,
        }, ensure_ascii=False)

    def _publish_meta(self):
        msg = String()
        msg.data = self.meta_payload
        self.meta_pub.publish(msg)

    def _publish_phase(self):
        msg = String()
        msg.data = self.phase
        self.phase_pub.publish(msg)

    # ==================== [NOWE: OBSŁUGA KOMEND START/STOP Z MOST_AI] ====================
    def cmd_callback(self, msg: String):
        raw = msg.data.strip()
        cmd = raw.lower()
        overrides = {}

        if raw.startswith('{'):
            try:
                parsed = json.loads(raw)
                cmd = str(parsed.get('cmd', '')).lower()
                overrides = parsed
            except json.JSONDecodeError:
                pass

        if cmd == 'start':
            if 'radius_x' in overrides:
                self.radius_x = float(overrides['radius_x'])
            if 'radius_y' in overrides:
                self.radius_y = float(overrides['radius_y'])
            if 'altitude' in overrides:
                self.altitude = float(overrides['altitude'])
            if 'z_amp' in overrides:
                self.z_amp = float(overrides['z_amp'])
            if 'omega' in overrides:
                self.omega = float(overrides['omega'])
            if 'duration_sec' in overrides:
                self.duration_sec = float(overrides['duration_sec'])
            if 'takeoff_sec' in overrides:
                self.takeoff_sec = float(overrides['takeoff_sec'])
            self._rebuild_meta_payload()
            self._start_run()

        elif cmd == 'stop':
            self.running = False
            self.hold_after_done = False
            self.start_time = None
            self.phase = 'IDLE'
            active_msg = Bool()
            active_msg.data = False
            self.active_pub.publish(active_msg)
            self._publish_phase()
            self.get_logger().info('Otrzymano STOP -> zatrzymano publikację setpointów (faza IDLE).')

    def _start_run(self):
        self.start_time = None  # zostanie zatrzaśnięte przy pierwszym ważnym tyknięciu zegara symulacji
        self.running = True
        self.hold_after_done = True
        self.final_pose = None
        self.phase = 'INIT'
        self._publish_meta()
        self.get_logger().info(
            f'START CYKLU [lissajous_3d_123]: Ax={self.radius_x}m, Ay={self.radius_y}m, '
            f'Z={self.altitude}±{self.z_amp}m, omega={self.omega} rad/s, '
            f'start={self.takeoff_sec}s, lot={self.duration_sec}s'
        )
    # =====================================================================================

    def _evaluate_trajectory(self, t: float):
        """
        Zwraca (x, y, z, yaw) dla czasu trajektorii t >= 0.
        Startuje i kończy dokładnie w (0, 0, altitude), z płynną ewolucją w X, Y i Z.
        """
        w = self.omega
        x = self.radius_x * math.sin(w * t)
        y = self.radius_y * math.sin(2.0 * w * t)
        z = self.altitude + self.z_amp * math.sin(3.0 * w * t)

        vx = self.radius_x * w * math.cos(w * t)
        vy = 2.0 * self.radius_y * w * math.cos(2.0 * w * t)

        if self.look_ahead_yaw and math.hypot(vx, vy) > 0.05:
            yaw = math.atan2(vy, vx)
            self.last_valid_yaw = yaw
        else:
            yaw = self.last_valid_yaw

        return x, y, z, yaw

    def timer_callback(self):
        now = self.get_clock().now()
        # Ochrona dla use_sim_time=True zanim pojawi się pierwsza wiadomość /clock
        if now.nanoseconds == 0:
            return

        self.tick_count += 1
        if self.tick_count % 25 == 0:
            self._publish_phase()
            if self.running:
                self._publish_meta()

        if not self.running and not self.hold_after_done:
            return

        if self.start_time is None:
            self.start_time = now

        elapsed = (now - self.start_time).nanoseconds / 1e9
        if elapsed < 0.0:
            self.get_logger().warning('Wykryto restart zegara Gazebo -> przejście generatora w IDLE.')
            self.running = False
            self.hold_after_done = False
            self.start_time = None
            self.phase = 'IDLE'
            active_msg = Bool()
            active_msg.data = False
            self.active_pub.publish(active_msg)
            self._publish_phase()
            return

        active_msg = Bool()

        if elapsed < self.takeoff_sec:
            if self.phase != 'TAKEOFF':
                self.phase = 'TAKEOFF'
                self._publish_meta()
                self._publish_phase()
                self.get_logger().info(f'FAZA 1/3 [TAKEOFF]: powrót do (0, 0, {self.altitude}m) ({self.takeoff_sec:.1f}s)...')
            x, y, z, yaw = self._evaluate_trajectory(0.0)
            active_msg.data = False

        elif elapsed < self.takeoff_sec + self.duration_sec:
            if self.phase != 'TRACKING':
                self.phase = 'TRACKING'
                self._publish_meta()
                self._publish_phase()
                self.get_logger().info('FAZA 2/3 [TRACKING]: start agresywnej trajektorii Lissajous 3D (1:2:3)!')
            t_traj = elapsed - self.takeoff_sec
            x, y, z, yaw = self._evaluate_trajectory(t_traj)
            self.final_pose = (x, y, z, yaw)
            active_msg.data = True

        else:
            if self.phase != 'DONE':
                self.phase = 'DONE'
                self.running = False
                self.hold_after_done = False
                self._publish_phase()
                self.get_logger().info('FAZA 3/3 [DONE]: pętla ukończona -> zatrzymanie setpointów do resetu.')
            active_msg.data = False
            self.active_pub.publish(active_msg)
            return
            if self.final_pose is None:
                self.final_pose = self._evaluate_trajectory(self.duration_sec)
            x, y, z, yaw = self.final_pose
            active_msg.data = False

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
