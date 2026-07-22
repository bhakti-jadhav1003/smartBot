#!/usr/bin/env python3
"""
keyboard_teleop.py  —  Keyboard teleoperation for the diff-drive robot.

Your job: read keypresses from the terminal and publish geometry_msgs/Twist
messages on /cmd_vel so the robot moves accordingly.

Controls to implement
---------------------
  W / ↑   : forward
  S / ↓   : backward
  A / ←   : turn left
  D / →   : turn right
  Q        : forward-left arc
  E        : forward-right arc
  SPACE    : full stop (zero all velocity)
  + / =    : increase speed by 10 %
  - / _    : decrease speed by 10 %
  Ctrl-C   : quit cleanly, publish one final zero-velocity message

Stop-on-release semantics: the robot should stop when no recognised key
is pressed (treat any unknown key as a stop command).

ROS 2 parameters (already declared for you):
  ~linear_speed   (float, default 0.3)  m/s base forward/backward speed
  ~angular_speed  (float, default 0.8)  rad/s base turn speed
  ~publish_hz     (float, default 20.0) publish rate in Hz
  ~cmd_vel_topic  (str,   default /cmd_vel)

Hints
-----
- Use the `tty` and `termios` stdlib modules to read single keypresses
  without waiting for Enter.
- Arrow keys arrive as 3-byte ANSI escape sequences: ESC [ X
  (e.g. up arrow = '\\x1b[A').  Read the first byte; if it is '\\x1b',
  read two more bytes and concatenate.
- Run the ROS executor (rclpy.spin) in a background thread so the
  publish timer keeps firing while your key-reading loop blocks on stdin.
- Always restore terminal settings and publish a zero Twist on exit,
  even if an exception occurs — otherwise the terminal stays in raw mode.

Usage:
  ros2 run diff_drive_robot keyboard_teleop.py
  ros2 run diff_drive_robot keyboard_teleop.py --ros-args \
      -p linear_speed:=0.5 -p angular_speed:=1.2
"""
# navigate() is called by the timer after every timer_period 
#given where the robot is right now, what one Twist command should I send this instant?
import sys #gives access to sys.stdin the input stream //lets you read from the keyboard
import tty
import termios
import threading
#everytime keyboard waits till we press enter before sending the input to the program these 4 lines allow to turnn that off and send each command as soon as it is pressed

import rclpy #basic ros tool kit
from rclpy.node import Node
from geometry_msgs.msg import Twist#message type 

SPEED_STEP = 0.1   # fractional speed change per +/- keypress  #each time you press +/- change the speed by 10%
SPEED_MIN  = 0.05  #these are the speed limits you can slow down to 0 or increase speed beyond limits
SPEED_MAX  = 2.0


class KeyboardTeleop(Node):
    def __init__(self):
        super().__init__('keyboard_teleop')#registers the node with ros under the name keyboard_teleop //this is what seen under ros node list

        # ── parameters (do not change these) ────────────────────────────────
        self.declare_parameter('linear_speed',  0.3)#there is a para named linear speed and its default value is 0.3
        self.declare_parameter('angular_speed', 0.8)
        self.declare_parameter('publish_hz',    20.0)
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')

        self._lin_speed = self.get_parameter('linear_speed').value#get the actual value and save it
        self._ang_speed = self.get_parameter('angular_speed').value
        hz              = self.get_parameter('publish_hz').value
        topic           = self.get_parameter('cmd_vel_topic').value

        # ── state ────────────────────────────────────────────────────────────
        self._lin_x: float = 0.0#how much to move forward/backward right now
        self._ang_z: float = 0.0#how much to turn right now
        self._lock  = threading.Lock()#initally both the dials are set to 0 means the car is not moving

        # ── ROS publisher + timer (do not change these) ───────────────────
        self._pub = self.create_publisher(Twist, topic, 10)#this sets up a mega phone
        self.create_timer(1.0 / hz, self._publish_cb)#this sets an alarm clock which rings every fraction of second and calls a function named _publish_cb each time it runs automatically

        self.get_logger().info(
            f'keyboard_teleop ready  |  lin={self._lin_speed:.2f} m/s  '
            f'ang={self._ang_speed:.2f} rad/s  topic={topic}')

    # ── TODO 1: publish timer callback ───────────────────────────────────────
    def _publish_cb(self):
      #every 1/20 the sec the alarm clock/ros timer rings and this function is called automatically and it looks at the two dials and shouts out the values through megaphone
        """
        Called automatically at ~publish_hz Hz by the ROS timer.

        Read self._lin_x and self._ang_z (use self._lock when accessing them),
        build a Twist message, and publish it on self._pub.

        A Twist has two relevant fields:
          msg.linear.x  = forward/backward speed  (m/s)
          msg.angular.z = left/right rotation rate (rad/s)
        """

        with self._lock:#it allows to access one at a time  #self._lock is not a func
            lin_vel=self._lin_x#why use temporary var instead of directly using self._lin_x to hold the lock for the shortest time possible;just to grab the values and store in temp var;once done we get off the lock
            ang_vel=self._ang_z
        msg=Twist()  #twist container which stores the two values #store the container into a var msg which can be referred to the megaphone
        msg.linear.x=lin_vel #use dots to get into the container and then the linear and x
        msg.angular.z=ang_vel
        self._pub.publish(msg) #self._pub is the megaphone build in the init and .publish(msg) means telling the megaphone to publish

        

    # ── TODO 2: velocity helpers ──────────────────────────────────────────────
    def _set_velocity(self, lin_factor: float, ang_factor: float):
        """
        Set the current commanded velocity.

        Multiply self._lin_speed by lin_factor  → self._lin_x
        Multiply self._ang_speed by ang_factor  → self._ang_z

        Acquire self._lock before writing.
        """
        #self._lin_speed and self._ang_z are providing mag and ang_factor and lin_factor provide the direction
        
        with self._lock:
            self._lin_x = self._lin_speed * lin_factor
            self._ang_z = self._ang_speed * ang_factor
        

    def _stop(self):
        """Set both self._lin_x and self._ang_z to 0.0 (acquire self._lock)."""
        with self._lock:
            self._lin_x = 0.0 #velocity is 0
            self._ang_z = 0.0

    def _change_speed(self, delta: float):
        """
        Increase or decrease both self._lin_speed and self._ang_speed by delta.
        Clamp to [SPEED_MIN, SPEED_MAX].
        Log the new values with self.get_logger().info(...).
        """
        self._lin_speed=min(SPEED_MAX,max(SPEED_MIN,self._lin_speed+delta))#this is a method to clamp a value btw speed max and min
        self._ang_speed=min(SPEED_MAX,max(SPEED_MIN,self._ang_speed+delta))#if the velocity is less than the min take the max of two means increase the value to min
        #and if the velocity is greater than max then lower it back to the min of two that is the max
        self.get_logger().info(f'speed updated | lin={self._lin_speed:.2f} m/s ang={self._ang_speed:.2f} rad/s')
        #self.get_logger() fetches that node's logger object, and .info(...) tells it to print the message at the "info" severity level.
        

    # ── TODO 3: key reading loop ──────────────────────────────────────────────
    def read_keys(self):
        """
        Blocking loop that reads keypresses and updates velocity state.

        Steps:
        1. Save terminal settings with termios.tcgetattr(sys.stdin).
        2. Print a short banner so the user knows what keys to press.
        3. Loop while rclpy.ok():
             a. Read one keypress (handle arrow-key escape sequences).
             b. Ctrl-C ('\\x03') → break out of the loop.
             c. SPACE           → call self._stop().
             d. '+' or '='      → call self._change_speed(+step).
             e. '-' or '_'      → call self._change_speed(-step).
             f. Recognised motion key → call self._set_velocity(lin_f, ang_f).
             g. Unknown key     → call self._stop() (stop-on-release semantics).
        4. In a finally block:
             - Restore terminal settings.
             - Call self._stop() then self._publish_cb() to send a final
               zero-velocity message before exiting.

        Use tty.setraw(sys.stdin.fileno()) before each read and restore
        settings immediately after — or wrap everything in a try/finally.
        """
        old_settings = termios.tcgetattr(sys.stdin)
        print("""
               Keyboard Teleop
               W/↑ forward   S/↓ backward   A/← left   D/→ right
               Q forward-left arc   E forward-right arc
               SPACE stop   +/- speed up/down   Ctrl-C quit
              """)
        try:
            while rclpy.ok():
                tty.setraw(sys.stdin.fileno())
                ch = sys.stdin.read(1)
                if ch == '\x1b':          # start of an arrow-key escape sequence
                    ch += sys.stdin.read(2)
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)

                if ch == '\x03':                       # Ctrl-C
                    break
                elif ch == ' ':                        # stop
                    self._stop()
                elif ch in ('+', '='):
                    self._change_speed(SPEED_STEP)
                elif ch in ('-', '_'):
                    self._change_speed(-SPEED_STEP)
                elif ch in ('w', 'W', '\x1b[A'):        # forward
                    self._set_velocity(1.0, 0.0)
                elif ch in ('s', 'S', '\x1b[B'):        # backward
                    self._set_velocity(-1.0, 0.0)
                elif ch in ('a', 'A', '\x1b[D'):        # turn left
                    self._set_velocity(0.0, 1.0)
                elif ch in ('d', 'D', '\x1b[C'):        # turn right
                    self._set_velocity(0.0, -1.0)
                elif ch in ('q', 'Q'):                  # forward-left arc
                    self._set_velocity(1.0, 1.0)
                elif ch in ('e', 'E'):                  # forward-right arc
                    self._set_velocity(1.0, -1.0)
                else:                                   # unknown key -> stop
                    self._stop()
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            self._stop()
            self._publish_cb()


def main(args=None):
    rclpy.init(args=args)
    node = KeyboardTeleop()

    # Spin ROS in a background thread so the timer keeps publishing
    # while the main thread blocks waiting for keypresses.
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        node.read_keys()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()