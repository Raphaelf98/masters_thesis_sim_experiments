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


    def reset(self) -> None:
        """Reset the simulation and the configuration."""
        # Note: has to be in this specific order because spline has to be for reset state
        self._sim.setState(*self.init_state)
        self._sim.resetSplineRef()
    def run_gripper(self,
        n_steps: float,
        tau: float = 1e-2):
        width = 0
        speed = 0.1
        force = 20
        self._sim.closeGripper('l_gripper', width=width, speed=speed, force=force)
        sim_steps = int(n_steps // tau)
        for i in range(1, sim_steps + 1):
            self._sim.step([], tau, ry.ControlMode.spline)
            # self.config.view()
    def get_sim_pcl(self, C:ry.Config) -> np.ndarray:
        cam_view = ry.CameraView(C)
        cam_view.setCamera(C.getFrame('topCamera'))
        fxycx = cam_view.getFxycxy()
        K = C.getFrame('topCamera')
        _, depth = self._sim.getImageAndDepth()
    

        return ry.depthImage2PointCloud(depth,fxycx)
    def run_trajectory(
        self,
        path: np.ndarray,
        n_steps: float,
        tau: float = 1e-2,
        real_time: bool = False,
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
        sim_steps = int(n_steps // tau)
        times = np.linspace(n_steps / path.shape[-2], n_steps, path.shape[-2])
        self._sim.setSplineRef(path=path, times=times)
        
       
        
        for i in range(1, sim_steps + 1):
            self._sim.step([], tau, ry.ControlMode.spline)
            if real_time:
                time.sleep(tau)
            # self.config.view()

        # Reset simulation and environments (no need yet) 
        # self.reset()

        return 0