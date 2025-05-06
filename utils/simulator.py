"""Module to run trajectories in simulation."""
import time

import numpy as np
import robotic as ry
from robotic import SimulationEngine


class Simulator:
    """Wrapper class for ry Simulator, with functionality to run a simulation."""

    def __init__(
        self,
        config: ry.Config,
        engine: SimulationEngine = SimulationEngine.physx,
        verbose: int = 0,
    ):
        self._sim = ry.Simulation(config, engine, verbose=verbose)
        self.config = config
        self.init_state = self._sim.getState()
        self.tau = 5e-3
        self.times = 1.
        self.sim_steps = int(self.times // self.tau)
        self.REAL_TIME_SIM = True

    def reset(self) -> None:
        """Reset the simulation and the configuration."""
        # Note: has to be in this specific order because spline has to be for reset state
        self._sim.setState(*self.init_state)
        self._sim.resetSplineRef()

    def close_gripper(self):
        # self._sim.closeGripper("l_gripper")
        self._sim.moveGripper("l_gripper", 0.0)
        for _ in range(300):
            self._sim.step([], self.tau, ry.ControlMode.spline)
            if  self.REAL_TIME_SIM:
                time.sleep(self.tau)
                self.config.view()
    def open_gripper(self):
        # self._sim.closeGripper("l_gripper")
        self._sim.moveGripper("l_gripper", 0.08)
        for _ in range(300):
            self._sim.step([], self.tau, ry.ControlMode.spline)
            if  self.REAL_TIME_SIM:
                time.sleep(self.tau)
                self.config.view()

    def get_sim_pcl(self,C, frame_name) -> np.ndarray:
        cam_view = ry.CameraView(C)
        cam_view.setCamera(C.getFrame(frame_name))
        fxycx = cam_view.getFxycxy()
        self._sim.addSensor("topCamera")
        _, depth = cam_view.computeImageAndDepth(C)
        
        # _, depth = self._sim.getImageAndDepth()
       
        return self._sim.depthData2pointCloud(depth,fxycx) #ry.depthImage2PointCloud(depth,fxycx)
    
    def run_trajectory(
        self,
        path: np.ndarray
        
    ) -> [np.ndarray, np.ndarray, np.ndarray, np.ndarray]: # type: ignore
        """Run a trajectory in simulation using the specified KOMO instance.

        Args:
            path:
                The planned trajectory from KOMO.
                Can also be an array of multiple trajectories.
            n_steps:
                The number of steps that the trajectory entails.
                For KOMO-based paths this is typically, phases * dur. per phase.
            n_scenes:
                Specifies how many scenes in parallel are being used.
            tau:
                The time interval between steps in the simulation in seconds.
            real_time:
                Whether the display will be in real_time or not.

        Returns:
            frame_trajectory: The sequence of frame states along the simulated traj.
            joint_trajectory: The sequence of joint states along the simulated traj.
        """

        self._sim.setSplineRef(path=path, times=[self.times])
        
    
        for i in range(1, self.sim_steps + 1):
            self._sim.step([], self.tau, ry.ControlMode.spline)
            if self.REAL_TIME_SIM:
                time.sleep(self.tau)
                self.config.view()


        return 0