"""Module to run trajectories in simulation."""
import time

import numpy as np
import robotic as ry
from robotic import SimulationEngine


class Simulator:
    """Wrapper class for ry Simulator, with functionality to run a simulation."""

    def __init__(
        self,
        C: ry.Config,
        engine: SimulationEngine = SimulationEngine.physx,
        cam_frame =None,
        real_time_sim: bool = True,
        verbose: int = 0,
        tau: float = 5e-4,
    ):
        self._sim = ry.Simulation(C, engine, verbose=verbose)
        self.C = C
        self.init_state = self._sim.getState()
        self.tau = float(tau)
        # self.times = 1.
        
        self.REAL_TIME_SIM = real_time_sim
        self.cam_view = ry.CameraView(C)
        self.camera_frame =cam_frame
        self.cam_view.setCamera(cam_frame)

    def reset(self) -> None:
        """Reset the simulation and the configuration."""
        # Note: has to be in this specific order because spline has to be for reset state
        self._sim.setState(*self._sim.getState())
        self._sim.resetSplineRef()
    def sync_objects(self, factor: int = 1) -> None: 
        for i in range(factor*3000):
            self._sim.step([], self.tau, ry.ControlMode.spline)
    def close_gripper(self):
        # self._sim.closeGripper("l_gripper")
        self._sim.moveGripper("l_gripper", 0.0)
        for i in range(3000):
            self._sim.step([], self.tau, ry.ControlMode.spline)
            if i%50==0 and self.REAL_TIME_SIM:
                time.sleep(self.tau)
                self.C.view()
    def open_gripper(self):
        # self._sim.closeGripper("l_gripper")
        self._sim.moveGripper("l_gripper", 0.08)
        for i in range(3000):
            self._sim.step([], self.tau, ry.ControlMode.spline)
            if i%50==0 and self.REAL_TIME_SIM:
                time.sleep(self.tau)
                self.C.view()

    def get_sim_pcl(self) -> np.ndarray:
        
        fxycx = [869.1169166564941, 869.1169166564941, 320.0, 180.0]
        self._sim.addSensor("topCamera")
     
        _, depth = self._sim.getImageAndDepth()
       
        return fxycx, depth , self._sim.depthData2pointCloud(depth,fxycx) #ry.depthImage2PointCloud(depth,fxycx)
    
    def run_trajectory(
        self,
        path: np.ndarray,
        time : float = 1.0,
        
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

        self._sim.setSplineRef(path=path, times=[time])
        
        sim_steps = int(time // self.tau)

        for i in range(1, sim_steps + 1):
            self._sim.step([], self.tau, ry.ControlMode.spline)
            if i%(self.tau*1e5)==0 and self.REAL_TIME_SIM:
                # time.sleep(self.tau)
                self.C.view()

        return True
    
    def delete(self):
        del self._sim