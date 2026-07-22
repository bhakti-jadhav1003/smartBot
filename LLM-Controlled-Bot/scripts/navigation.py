#!/usr/bin/env python3
"""
Custom obstacle-avoidance navigator (no Nav2 required).

All tuning values are ROS 2 parameters — override at launch:
  ros2 run diff_drive_robot navigation.py --ros-args \
      -p goal_x:=3.0 -p goal_y:=2.0 -p base_speed:=0.8
"""
# ros2 is a framework which allows diff parts of the robot to communicate with each other
import rclpy #it is a toolkit for writing ros2 programs in python
from rclpy.node import Node#in ros2 every program is bbuilt as a node;each independent program is a node which can send and recive messages this imports the blueprint of node so we can create our own
from geometry_msgs.msg import Twist #twist is a message type/data shape it is used to tell the robot move forward or turn has 2 components linear.x and angular.z
from sensor_msgs.msg import LaserScan # a data shape for laser sensor reading which stores the list of object distances from the robot
from nav_msgs.msg import Odometry# it is a data shape which stores the robots position and orientation
import math
import numpy as np


class ReliableObstacleNavigator(Node):# creating our own node on the top of node blueprint
    def __init__(self):
        super().__init__('obstacle_avoidance_navigator')#name of the node

        self.declare_parameter('goal_x',             5.0)#this is a list of parameters
        self.declare_parameter('goal_y',             4.0)#goal_x and goal_y are the target pt in the odom frame
        self.declare_parameter('obstacle_threshold', 1.0)# this is the min distance the object needs to be for the robot to react
        self.declare_parameter('clearance_required', 2.0)# when there is a obstacle and looking for a escape dirn how much open space is enough to consider that dirn safe
        self.declare_parameter('move_distance',      2.5)# after a robot moves in the escape dirn how far the robot has to move to recheck the things
        self.declare_parameter('scan_angle_deg',     60.0)
        self.declare_parameter('front_angle_deg',    30.0)
        self.declare_parameter('base_speed',         1.5)#max linear speed
        self.declare_parameter('turn_speed',         3.5)#max angular/turning speed
        self.declare_parameter('goal_tolerance',     0.3)# what is the distance btw the target and the robot that is counted as arrived 
        self.declare_parameter('timer_period',       0.05)# this is the time interval after which the robot checks everything 
        self.declare_parameter('cmd_vel_topic',  '/cmd_vel')# topics are the channels which the nodes use to communicate
        self.declare_parameter('scan_topic',     '/scan')# just rename the topic names
        self.declare_parameter('odom_topic',     '/odom')

        self.goal = [# this is a list which stores the current values of x and y of the goal
            self.get_parameter('goal_x').value,#to avoid calling get_parameter repeatedly by the rest of the code 
            self.get_parameter('goal_y').value,
        ]
        self.obstacle_threshold = self.get_parameter('obstacle_threshold').value# just store the values in the variables
        self.clearance_required = self.get_parameter('clearance_required').value
        self.move_distance      = self.get_parameter('move_distance').value
        self.scan_angle         = math.radians(self.get_parameter('scan_angle_deg').value)# convert the angles into rad as the python math functions expect angles in rad
        self.front_angle_range  = math.radians(self.get_parameter('front_angle_deg').value)
        self.base_speed         = self.get_parameter('base_speed').value
        self.turn_speed         = self.get_parameter('turn_speed').value
        self.goal_tolerance     = self.get_parameter('goal_tolerance').value

        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value# no self as they are local variables needed in next few lines not calss
        scan_topic    = self.get_parameter('scan_topic').value
        odom_topic    = self.get_parameter('odom_topic').value

        self.cmd_vel_pub = self.create_publisher(Twist, cmd_vel_topic, 10)# create a publisher(sends messages) of type twist on the topic/chanel cmd_vel 
        self.scan_sub = self.create_subscription(# it listens laserscan messages on the scan topic and auto calls the funcn scan_call_back when a message is recieved
            LaserScan, scan_topic, self.scan_callback, 10)
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odom_callback, 10)

        self.state      = 'GOAL_SEEK'
        self.robot_pos  = [0.0, 0.0, 0.0]   # x, y, yaw
        self.start_pos  = [0.0, 0.0]
        self.target_yaw = 0.0
        self.laser_ranges: list = []
        self.laser_angles: list = []

        timer_period = self.get_parameter('timer_period').value# get the value
        self.create_timer(timer_period, self.navigate)# create a repeating alarm clock which will decide what the robot should do

        self.get_logger().info(
            f'Navigator ready. Goal: ({self.goal[0]}, {self.goal[1]})')

    # ------------------------------------------------------------------
    # Callbacks — do not modify
    # ------------------------------------------------------------------
    def odom_callback(self, msg):#
        self.robot_pos[0] = msg.pose.pose.position.x#every time the robot's new position arrives store them in the list
        self.robot_pos[1] = msg.pose.pose.position.y
        q = msg.pose.pose.orientation# robot's orirentation is stores internally as quaternion (x,y,z,w)
        self.robot_pos[2] = math.atan2(#this converts the quaternion data into simple yaw angle
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y ** 2 + q.z ** 2))

    def scan_callback(self, msg):
        self.laser_ranges = msg.ranges
        if len(self.laser_angles) != len(msg.ranges):
            self.laser_angles = [
                msg.angle_min + i * msg.angle_increment
                for i in range(len(msg.ranges))]

    def distance_moved(self):
        return math.hypot(
            self.robot_pos[0] - self.start_pos[0],
            self.robot_pos[1] - self.start_pos[1])


    def normalize_angle(self, angle):# wraps any angle into the range [-pi, pi] so the robot always turns the shortest way
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle

    def clamp(self, value, lo, hi): # restricts value to stay within [lo, hi]
        return max(lo, min(hi, value))

    # ------------------------------------------------------------------
    # TODO 1 — Front obstacle distance
    # ------------------------------------------------------------------
    def get_front_obstacle_distance(self):
        """
        Return the minimum lidar range within self.front_angle_range of
        straight ahead. Return float('inf') if no scan data is available.

        Use self.laser_ranges and self.laser_angles.
        """
        #it takes no extra input other than the data stored in the self(the lidar readings collected by scan_callback)
        if not self.laser_ranges or not self.laser_angles: # If no laser data has been received yet, we cannot detect obstacles # so return infinity (treat it as no obstacle ahead)
            return float('inf')#return infinity means no obstacle ahead or obstacle at infinite dis
        half_front=self.front_angle_range/2.0 # Convert the full front-view angle into half-angle. # Example: if front_angle_range = 30°, we check from -15° to +15° # around the robot's forward direction.
        min_dis=float('inf')#start with inf so if any smaller distance object is found it is replaced with that
        for r,a in zip(self.laser_ranges,self.laser_angles): #these are the 2 lists which store the angles and distance of the obstacle ;# Pair every laser distance reading with its corresponding angle.
            if abs(a)<=half_front:# consider the objects only in the range of -15 to 15 roughly straight no other angles
                if math.isfinite(r) and r>0.0:# after the angle check check if the r is finite and positive as it may have nan=>invalid measurement and inf=>no object detected in the angle range
                    min_dis=min(min_dis,r) #keep a track of the closest obstacle in front and keep on updating it

        return min_dis





        

    # ------------------------------------------------------------------
    # TODO 2 — Clear direction search(not clear to be understood later)
    # ------------------------------------------------------------------
    def find_clear_direction(self):
        """
        Scan candidate headings between -90° and +90° (relative to the robot).
        For each sector, compute the minimum range. Pick the heading whose
        minimum range exceeds self.clearance_required and is the largest.

        Return (True, absolute_yaw)  if a clear direction is found.
        Return (False, goal_yaw)     if nothing is clear (fall back to goal).

        Use self.laser_ranges, self.laser_angles, self.scan_angle,
        self.clearance_required, and self.robot_pos.
        """# if there is a wall/obstacle in front this function helps to find the most safe and clear dirn to go
        #Look left and right ;Find the direction with maximum clearance ;Return that direction
        goal_yaw = math.atan2(# find the goal direction ; angle from the robots current orientation to the goal
            self.goal[1] - self.robot_pos[1],
            self.goal[0] - self.robot_pos[0]
        )

        best_clearance = -float('inf')# stores the amount of free space in the best direction found so far
        best_heading = None# stores the best escape direction found so far

        for angle_deg in range(-90, 91, 1):# changing by 1 degree will have almost no change in clearance
            # considers all the angles from -90 to 90 with an interval of 1
            candidate = math.radians(angle_deg)# converting the angle into radian

            sector_min = float('inf')# stores the object which is at the min dis from the robot at that angle

            for r, a in zip(self.laser_ranges, self.laser_angles):# loop over the laser scan values

                if abs(a - candidate) <= self.scan_angle / 2.0:

                    if math.isfinite(r) and r > 0.0:
                        sector_min = min(sector_min, r)

            if sector_min > self.clearance_required:

                if sector_min > best_clearance:
                    best_clearance = sector_min
                    best_heading = candidate

        if best_heading is not None:

            absolute_yaw = self.robot_pos[2] + best_heading

            return True, absolute_yaw

        return False, goal_yaw
        


        
        

    # ------------------------------------------------------------------
    # TODO 3 — Navigation FSM
    # ------------------------------------------------------------------
    def navigate(self):
        """
        Timer callback — runs every self.timer_period seconds.

        States: GOAL_SEEK → FIND_CLEAR → MOVE_CLEAR → REALIGN → GOAL_SEEK

        GOAL_SEEK:
          - If within self.goal_tolerance of goal, stop and return.
          - If obstacle closer than self.obstacle_threshold, switch to FIND_CLEAR.
          - Otherwise drive toward the goal: scale linear speed by heading
            alignment, correct heading with angular velocity.

        FIND_CLEAR:
          - Call find_clear_direction() to pick self.target_yaw.
          - Rotate toward it. Once within 5° switch to MOVE_CLEAR and
            record self.start_pos.

        MOVE_CLEAR:
          - Drive forward along self.target_yaw.
          - If self.distance_moved() >= self.move_distance → REALIGN.
          - If a new obstacle appears → back to FIND_CLEAR.

        REALIGN:
          - Rotate back toward the goal.
          - Once within 5° → back to GOAL_SEEK.

        Clamp all twist values to ±self.base_speed / ±self.turn_speed.
        Guard against NaN before publishing.
        """
        twist = Twist() # A fresh, zeroed Twist() is created every tick (so if nothing sets it, the robot stops
        gx, gy = self.goal # these are the coordinates of the goal
        dx = gx - self.robot_pos[0] # the vector from the robot to the goal
        dy = gy - self.robot_pos[1]
        dist_to_goal = math.hypot(dx, dy) # it is the straight line distance btw robot and goal
        goal_yaw = math.atan2(dy, dx) # absolute angle from robot's position to goal (world frame)
 
        if self.state == 'GOAL_SEEK':
            if dist_to_goal <= self.goal_tolerance:# check if the goal is already reached
                self.cmd_vel_pub.publish(Twist())  # zero everything, we've arrived and print the twist message and return from the navigate call the timer will call it back again and the robot stops as it is within the tolerance
                return
 
            front_dist = self.get_front_obstacle_distance() # distance of the obstacle from the robot
            if front_dist < self.obstacle_threshold:# check if the obstacle is within the threshold
                self.state = 'FIND_CLEAR'# if the obstacle is within the threshold while moving towards the goal switch state to finding the clear path
                self.get_logger().info('Obstacle ahead -> FIND_CLEAR')
                # don't publish a motion command this cycle, let the next tick handle it
            else:# else move in the goal direction
                heading_error = self.normalize_angle(goal_yaw - self.robot_pos[2]) # what is the diff in the robot heading angle and goal yaw and normalise it btw -pi to pi so it finds the shortest way
                twist.angular.z = self.turn_speed * heading_error ##the angular speed is proportional to the error more error more turn
                # slow down / stop turning-in-place when badly misaligned; drive full
                # speed only when roughly pointed at the goal
                alignment = max(0.0, math.cos(heading_error))# alignment is 1 if goal dirn is exactly matching the robot's when there is 0 error
                twist.linear.x = self.base_speed * alignment# linear speed is proportional to cos of error or non linear relationship
                # if the error in linear dis is greater the speed is slow 
                # if the error is large just make the velocity 0 not -ve
 # twist describes velocity how fast and in which dirn
        elif self.state == 'FIND_CLEAR':# finding the clear dirn
            found, self.target_yaw = self.find_clear_direction()# how much angle to turn to get a clear direction ; normalise wraps the error into [-pi,pi]
            heading_error = self.normalize_angle(self.target_yaw - self.robot_pos[2])# how much the robot has to turn from its heading dirn to the clear dirn
            if abs(heading_error) < math.radians(5.0):# if the robot is now within the 5 degree of target angle 
                self.state = 'MOVE_CLEAR' # the state switches to move clear
                self.start_pos = [self.robot_pos[0], self.robot_pos[1]] # set the current position of the robot to the starting position
                self.get_logger().info('Aligned with clear heading -> MOVE_CLEAR')
            else:# if the angle diff is large stop moving start rotating in place
                twist.angular.z = self.turn_speed * heading_error # set twist angular value and linear to be 0
                twist.linear.x = 0.0  # rotate in place, don't creep forward while turning
 
        elif self.state == 'MOVE_CLEAR':# the clear dirn is found now move in that dirn
            front_dist = self.get_front_obstacle_distance()# check if any obstacles on the way
            if front_dist < self.obstacle_threshold:
                # something new appeared (or the clear heading wasn't actually clear
                # far enough ahead) - re-scan for a direction instead of driving into it
                self.state = 'FIND_CLEAR'# if there is an obstacle in the threshold change the state to find clear
                self.get_logger().info('New obstacle while moving -> FIND_CLEAR')
            elif self.distance_moved() >= self.move_distance:# if moved distance is greater than required change the state to realign
                self.state = 'REALIGN'
                self.get_logger().info('Cleared obstacle -> REALIGN')
            else:# else keep moving as there is no obstacle in the path and the distance to be moved is greater than moved distance
                heading_error = self.normalize_angle(self.target_yaw - self.robot_pos[2])# finding the error 
                twist.angular.z = self.turn_speed * heading_error  # small corrections to stay on target_yaw
                twist.linear.x = self.base_speed
 
        elif self.state == 'REALIGN':# correcting the error in the angle  
            heading_error = self.normalize_angle(goal_yaw - self.robot_pos[2])
            if abs(heading_error) < math.radians(5.0): # if the error is small change state to goal seek
                self.state = 'GOAL_SEEK'
                self.get_logger().info('Realigned with goal -> GOAL_SEEK')
            else:# else rotate in place to align then move
                twist.angular.z = self.turn_speed * heading_error
                twist.linear.x = 0.0  # rotate in place back toward the goal
 
        # ---- safety net: guard NaN, then clamp to the configured limits ----
        if math.isnan(twist.linear.x) or math.isnan(twist.angular.z):# if any of the component is nan the whole twist is discarded and replaced 0 to avoid sending garbage values to the motor
            twist = Twist()
 
        twist.linear.x = self.clamp(twist.linear.x, -self.base_speed, self.base_speed)# both the values are clamped btw the 2
        twist.angular.z = self.clamp(twist.angular.z, -self.turn_speed, self.turn_speed)
 
        self.cmd_vel_pub.publish(twist)        # the twist message is sent to the /cmd_vel


def main(args=None):
    rclpy.init(args=args)
    node = ReliableObstacleNavigator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()