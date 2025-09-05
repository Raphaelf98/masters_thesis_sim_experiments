

import numpy as np
import robotic as ry
# import traceback
from thesis_experiments.utils.utils import *
grasp_policies = {"boundary_grasps" : True, "kinematic_cost": True, "target_mask":True}
import time
import pickle
from thesis_experiments.utils.summary import ExperimentLog
from utils.simulator import Simulator

class GraspPolicy:
    def __init__(self,C:ry.Config, grasp_policies : dict, model: int,experiment_log : ExperimentLog=None,  camera_frame='realsense_cam_trans'):
        self.grasp_policies = grasp_policies
        self.C = C
        self.MODEL = model
        self.camera_frame = camera_frame
        self.log = experiment_log
    def build_grasp_policies(self, grasps:np.ndarray) -> np.ndarray:
        total_cost = np.zeros(len(grasps))
        # TODO 
        # Think about logical way to accumulate cost
        if self.grasp_policies["boundary_grasps"]:
            total_cost += self.compute_boundary_grasps(grasps)
        if self.grasp_policies["kinematic_cost"]:
            total_cost +=self.compute_kinematic_cost(grasps)
        if self.grasp_policies["target_mask"]:
            total_cost +=self.compute_target_mask(grasps)

        return total_cost
    
    def remove_boundary_grasps(self, grasps: list[dict], boundary_pts: np.ndarray, threshold: float = 0.05) -> list[dict]:
        """
        Remove grasps near the boundary points.

        Parameters
        ----------
        grasps : list of dict
            Each dict should have keys 'score', 'rotation' (3x3), and 'translation' (3,)
        boundary_pts : np.ndarray
            Nx3 array of boundary points
        threshold : float
            Distance threshold for filtering out boundary grasps

        Returns
        -------
        list of dict
            Filtered list of grasps
        """
        print("Removing boundary grasps...")

        filtered_grasps = []

        for grasp in grasps:
            translation = grasp['contact_pts']
            dists = np.linalg.norm(boundary_pts - translation, axis=1)
            if np.any(dists < threshold):
                continue
            filtered_grasps.append(grasp)

        return filtered_grasps
    def compute_target_mask(self, grasps:np.ndarray) -> np.ndarray:
        pass

    def compute_kinematic_cost(self, grasps:np.ndarray) -> np.ndarray:
        kinematic_costs = []
        for i, grasp in enumerate(grasps):
            grasps_found = True
            grasp_rotation = grasp['rotation']
            grasp_translation = grasp['translation']
            grasp_depth = grasp['depth'] if grasp['depth'] is not None else 0.0
            grasp_width = grasp['width'] if grasp['width'] is not None else 0.0
            if grasps_found:
                #path, back_path = get_komo_path(C, grasp_rotation, grasp_translation, grasp_depth)
                grasp_str = 'grasp_' + str(i)
                grasp_goal = self.C.addFrame(grasp_str,self.camera_frame ).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)

                quat_trafo = get_model_quat_offset(self.MODEL)
                pre_grasp = 'way_' + str(2*i)
                final_grasp = 'way_' + str(2*i+1)
                
                way1 = self.C.addFrame(pre_grasp).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
                way2 = self.C.addFrame(final_grasp, pre_grasp).setRelativePosition([0, 0, -grasp_depth])

                ways = ry.KOMO_ManipulationHelper()
                ways.setup_sequence(self.C, 2, 1e-2, 1e-1,True,True, False)
                #ways.grasp_box(1., 'l_gripper', 'obj', 'l_palm', 'x', .02)
                if ry.__version__ == '0.2.9.dev2':
                    ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', final_grasp], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
                    ways.komo.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=self.C.getJointState()) 
                
                else:
                        
                    ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', final_grasp], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
                    ways.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=self.C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
                    #ways.addObjective([2.], ry.FS.poseDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
                try:
                    ret_0 = ways.solve(0)
                except Exception as e:
                    print(f"Error during KOMO solve: {e} \n skipping grasp")
                    continue

                

                eq = ret_0.eq
                ineq = ret_0.ineq
                sos = ret_0.sos
                if self.log is not None:
                    cost = {'eq': eq, 'ineq': ineq, 'sos': sos}
                    self.log.log_komo_cost(cost)
                feas = 0
                if not ret_0.feasible:

                    # print('ret 0 not feasible')
                    continue
                motion1 = ways.sub_motion(0)
                motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
                ret_1 = motion1.solve(0)
                # motion1.view(True)
                if not ret_1.feasible:

                    # print('ret 1 not feasible')
                    continue
            
                motion2 = ways.sub_motion(1)
                ret_2 = motion2.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
                # motion2.view(True)
                if not ret_2.feasible:

                    # print('ret 2 not feasible')
                    continue
                total_cost = eq + ineq + sos 
                
                kinematic_costs.append([i, total_cost])
        for i in range(len(grasps)):
            pre_grasp = 'way_' + str(2*i)
            final_grasp = 'way_' + str(2*i+1)      
            grasp_str = 'grasp_' + str(i)
            self.C.delFrame(pre_grasp)
            self.C.delFrame(final_grasp)   
            self.C.delFrame(grasp_str)
        return kinematic_costs
    
    def get_boundary_filtered_grasp(self,grasps:np.ndarray, boundary_points:np.ndarray):
        
        filtered_grasps = self.remove_boundary_grasps(grasps, boundary_points)
        print(f'found #{len(grasps) - len(filtered_grasps)} boundary grasps and #{len(grasps)} in total')
        
        if len(filtered_grasps) == 0: 
            print('No object grasps found')
            optimal_grasp = None
        else:
            
            grasps = sorted(filtered_grasps, key= lambda x: x['score'], reverse=True)
            optimal_grasp=grasps[0]
        
        if self.log is not None:
            self.log.log_grasps(grasps,filtered_grasps, optimal_grasp)
        return optimal_grasp, grasps
    
    def get_optimal_grasp(self, grasps:np.ndarray, boundary_points:np.ndarray):

        filtered_grasps = self.remove_boundary_grasps(grasps, boundary_points)
        # return filtered_grasps[0]
        optimal_grasp = None
        
        print(f'found #{len(grasps) - len(filtered_grasps)} boundary grasps and #{len(grasps)} in total')
        if len(filtered_grasps) == 0:
            if self.log is not None:
                self.log.log_grasps(grasps,filtered_grasps, optimal_grasp)
            print('Only boundary grasps found')
            return None
        scores = self.compute_kinematic_cost(filtered_grasps)
        if not scores:  # Check if scores is empty
            return None  # Return None if no valid grasps found

        # Sort scores by total cost (lower cost is better)
        sorted_scores = sorted(scores, key=lambda x: x[1])


        # Get the index of the best grasp
        best_grasp_idx = sorted_scores[0][0]
        print(f'---------------------OPTIMAL GRASP------------------- idx {best_grasp_idx} score: {sorted_scores[0][1]}')
        # Return the best grasp
        optimal_grasp = filtered_grasps[best_grasp_idx]
        
        if self.log is not None:
            self.log.log_grasps(grasps,filtered_grasps, optimal_grasp)
        return optimal_grasp
        return {'grasp_rotation':grasps[0]['rotation'], 
                'grasp_translation':grasps[0]['translation'], 
                'grasp_depth':grasps[0]['depth'] if grasps[0]['depth'] is not None else 0.0, 
                'grasp_width':grasps[0]['width']}
        # return self.build_grasp_policies(grasps)
        
class GraspPlanner:
    def __init__(self, C:ry.Config, config:dict, log: ExperimentLog=None, MODEL="ContactGraspNet", mode="sim"):
        self.vis_config = config['VISUALIZATION']
        self.botop_config = config['BOTOP']
        grasp_policies = {"boundary_grasps" : True, "kinematic_cost": True, "target_mask":False}
        self.log = log
        self.policy = GraspPolicy(C, grasp_policies, MODEL, experiment_log=self.log, camera_frame='topCamera')
        self.MODEL = MODEL
        
        self.mode = mode
        self.gripper_home_position = [-2.75493493e-14,  2.5e-01,  1.26678344e+00]
        self.gripper_home_quaternion = [-0.77559594, -0.19804216,  0.14828359, -0.58072559]
    def build_model(self, model):
        pass
    def launch_model_server(self, model_id):
        """
        Request the remote launcher to start the model server (if not running).
        Stores the returned port for future communication.
        """
        context = zmq.Context()
        socket = context.socket(zmq.REQ)
        socket.connect(self.launcher_address)
        
        socket.send(pickle.dumps({'model_id': model_id}))
        response = pickle.loads(socket.recv())
        
        if response.get('status') == 'running':
            self.model_ports[model_id] = response['port']
            print(f"Model {model_id} running at port {response['port']}")
        else:
            raise RuntimeError(f"Failed to launch model {model_id}: {response.get('message')}")

    def request_inference(self, model_id, input_pcd, boundary=None):
        """
        Send a point cloud to the already-running model server.
        Automatically launches the server if it's not already tracked.
        """
        if model_id not in self.model_ports:
            self.launch_model_server(model_id)

        port = self.model_ports[model_id]
        context = zmq.Context()
        socket = context.socket(zmq.REQ)
        socket.connect(f"tcp://127.0.0.1:{port}")

        payload = {
            'model_id': model_id,
            'point_cloud': input_pcd,
            'boundary_pts': boundary
        }

        socket.send(pickle.dumps(payload))
        reply = pickle.loads(socket.recv())
        return reply


    def homing(self, C,bot,  gripper_position, gripper_quaternion):
        way1 = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(gripper_quaternion).setPosition(gripper_position)
        ways = ry.KOMO_ManipulationHelper()
        ways.setup_sequence(C, 1, 1e-2, 1e-1,True,True, False)
        ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way1'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
        ret = ways.solve(0)
        motion1 = ways.sub_motion(0)
        ret = motion1.solve(0)
        path = motion1.path
        
        bot.move(path, [self.botop_config['time_approach_motion']])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

        bot.gripperMove(ry.ArgWord._left) #open
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        return True
    def plan(self, C, grasps, boundary_points=None,  VIEW=False):
        # grasp = self.policy.get_optimal_grasp(grasps, boundary_points )
        print(f'Start planning with {len(grasps)} grasps')
        grasp,_ = self.policy.get_boundary_filtered_grasp(grasps, boundary_points )
       
        if grasp is None:
            return None, None
        C.addFrame('boundary', 'topCamera').setPointCloud(boundary_points, [0,250,0])
        C.view(VIEW)
        grasp_goal = C.addFrame('grasp','topCamera' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp['translation']).setRelativeRotationMatrix(grasp["rotation"])
        quat_trafo = get_model_quat_offset(self.MODEL)
        way1 = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
        way2 = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp['depth']-0.01])
        
        C.view(VIEW)
        ways = ry.KOMO_ManipulationHelper()
        ways.setup_sequence(C, 2, 1e-2, 1e-1,True,True, False)
        # ways.setup_sequence(C, 2, 1e-2, 1e-1, False, False, False)
        #ways.grasp_box(1., 'l_gripper', 'obj', 'l_palm', 'x', .02)
        if ry.__version__ == '0.2.9.dev2':
            ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.komo.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
        else:
            ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
            #ways.addObjective([2.], ry.FS.poseDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
        C.delFrame('way1')
        C.delFrame('way2')
        C.delFrame('grasp')
        C.delFrame('boundary')
        try:
            ret = ways.solve(0)
            # try:
            #     ret = ways.solve(0)
            # except Exception as e:
            #     print(f"Error during KOMO solve: {e} \n skipping grasp")
            #     # self.log.log_exception(traceback.format_exc())
            #     return None, None
            
            print('grasp costs/feasibilities:', ret) ## this info is a metric for how good/feasible the grasp is kinematically
            
            # ways.view(True)
            if not self.feasible(C,ret,ways):
                return None, None
        
            motion1 = ways.sub_motion(0)
            motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
            ret = motion1.solve(0)
            # try:
            #     ret = ways.solve(0)
            # except Exception as e:
            #     print(f"Error during KOMO solve approach: {e} \n skipping grasp")
            #     # self.log.log_exception(traceback.format_exc())
            #     return None, None
            # motion1.view(True)
            if not self.feasible(C,ret,ways):
                return None, None
        
            motion2 = ways.sub_motion(1)
            ret = motion2.solve(0)
            # try:
            #     ret = ways.solve(0) ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
            # except Exception as e:
            #     print(f"Error during KOMO solve move up: {e} \n skipping grasp")
            #     # self.log.log_exception(traceback.format_exc())
            #     return None, None  
            # motion2.view(True)
            if not self.feasible(C,ret,ways):
                return None, None
        
            return motion1.path, motion2.path
        except Exception as e:
            print(f"Error during KOMO solve: {e} \n skipping grasp")
            # self.log.log_exception(traceback.format_exc())
            return None, None
    
    def feasible(self,C, ret, ways):
        if not ret.feasible:
            if ry.__version__ == '0.2.9.dev2':
                print(ways.komo.report(True,plotOverTime=True))
            else:
                print(ways.report(True,plotOverTime=True))
            C.view(False)
            return False
        else:
            return True
        
    def pick_drop_plan(self, C, grasps, boundary_points=None, drop_point=None,  VIEW=False):
        # grasp = self.policy.get_optimal_grasp(grasps, boundary_points )
        grasp, _ = self.policy.get_boundary_filtered_grasp(grasps, boundary_points )
        if grasp is None:
            return None, None
        C.addFrame('boundary', 'topCamera').setPointCloud(boundary_points, [0,250,0])
        C.view(VIEW)
        grasp_goal = C.addFrame('grasp','topCamera' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp['translation']).setRelativeRotationMatrix(grasp["rotation"])
        quat_trafo = get_model_quat_offset(self.MODEL)
        grasp_offset = get_model_grasp_offset(self.MODEL)
        way1 = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
        way2 = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp['depth']-grasp_offset])
        way3 = C.addFrame('way3').setShape(ry.ST.marker, [.1]).setPosition(drop_point) #.setQuaternion(getQuaternionFromRotation(0,0,-180))
        
        C.view(VIEW)
        ways = ry.KOMO_ManipulationHelper()
        if self.mode == 'real':
            ways.setup_sequence(C, 2, 1e-2, 1e-1,False,True, False)
        else:
            ways.setup_sequence(C, 2, 1e-2, 1e-1,True,True, False)
        #ways.grasp_box(1., 'l_gripper', 'obj', 'l_palm', 'x', .02)
        
        if ry.__version__ == '0.2.9.dev2':
            ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.komo.addObjective([2.], ry.FS.poseDiff, ['l_gripper', 'way3'], ry.OT.eq, scale=[1e1]) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
        else:
            ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.addObjective([2.], ry.FS.poseDiff, ['l_gripper', 'way3'], ry.OT.eq, scale=[1e1]) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
        # ways.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState()) 
        #ways.addObjective([2.], ry.FS.poseDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
        ret = ways.solve(0)
        print('grasp costs/feasibilities:', ret) ## this info is a metric for how good/feasible the grasp is kinematically
        if self.vis_config['komo_view']:
            ways.komo.view(True)
    
        C.delFrame('way1')
        C.delFrame('way2')
        C.delFrame('grasp')
        C.delFrame('boundary')
        C.delFrame('way3')
        # ways.view(True)
        if not self.feasible(C,ret,ways):
            return None, None
        
        motion1 = ways.sub_motion(0)
        motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
        ret = motion1.solve(0)
        # motion1.view(True)
        if not self.feasible(C,ret,ways):
            return None, None
    
        motion2 = ways.sub_motion(1)
        ret = motion2.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
        # motion2.view(True)
        if not self.feasible(C,ret,ways):
            return None, None
        
        return motion1.path, motion2.path
    
    def table_clear_plan(self, C, grasps, drop_position=None, boundary_points=None, mode_switch_frames=None, VIEW=False, real_robot_offset=[0.0, 0.0, 0.0]):
        # grasp = self.policy.get_optimal_grasp(grasps, boundary_points )
        
        if boundary_points is None:
            if len(grasps)>0:
                grasp=grasps[0]
                
            else:
                print("No grasps in grasps")
                return None, None,None, None, grasps
        else:
            grasp, grasps = self.policy.get_boundary_filtered_grasp(grasps, boundary_points )
            
            if grasp is None:
                print("No grasps in grasps")
                return None, None,None, None, grasps
        
        if self.mode == 'sim':
            cam = 'topCamera'
            C.addFrame('boundary', cam).setPointCloud(boundary_points, [0,250,0])
        elif self.mode == 'real':
            C.addFrame('boundary', 'realsense_cam_trans').setPointCloud(boundary_points, [0,250,0])
            cam = "realsense_cam_trans"
        else:
            print("No valid mode set.")
            return None, None, None, None, grasps
        
        grasp_goal = C.addFrame('grasp',cam ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp['translation']).setRelativeRotationMatrix(grasp["rotation"])
        
        C.view(VIEW)
        
        quat_trafo = get_model_quat_offset(self.MODEL)
        grasp_offset = get_model_grasp_offset(self.MODEL)
        
        way1 = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
        
        goal_grasp = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition([real_robot_offset[0], real_robot_offset[1], -grasp['depth']-grasp_offset+real_robot_offset[2]])
        
        way3 = C.addFrame('way3', 'way2').setShape(ry.ST.marker, [.1]).setPosition(drop_position).setQuaternion(getQuaternionFromRotation(180,0,90))

        home = C.addFrame('way4', 'way3').setShape(ry.ST.marker, [.1]).setPosition(self.gripper_home_position).setQuaternion(self.gripper_home_quaternion)
        
        if False:
            grasp_dict = {}
            grasp_dict['pre_grasp'] = {"quat":QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo), "position":grasp_goal.getPosition()}
            grasp_dict['grasp'] = { "rel_position":[0, 0, -grasp['depth']-grasp_offset]}
            grasp_dict['drop'] = {"position": drop_position, "quat":getQuaternionFromRotation(180,0,90)}

            with open("debug_grasp.pkl", "wb") as f:
                pickle.dump(grasp_dict, f) 
        C.view(VIEW)
        ways = ry.KOMO_ManipulationHelper()
        if self.mode =="real":
            ways.setup_sequence(C, 4, 1e-2, 1e-1,False,False, False)
            print("real robot komo problem")
        else:
            ways.setup_sequence(C, 4, 1e-2, 1e-1,True,True, False)
        if ry.__version__ == '0.2.9.dev2':
            q = C.getJointState()
            print('=== joint state:', q)
            ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.komo.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState())
            ways.komo.addObjective([3.], ry.FS.positionDiff, ['l_gripper', 'way3'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.komo.addObjective([4.], ry.FS.poseDiff, ['l_gripper', 'way4'], ry.OT.eq, scale=[1e1]) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
            # ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.sos, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            # ways.komo.addObjective([2.], ry.FS.jointState, [], ry.OT.sos, scale=[1e1], target=C.getJointState())
            # ways.komo.addObjective([3.], ry.FS.positionDiff, ['l_gripper', 'way3'], ry.OT.sos, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            # ways.komo.addObjective([4.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState())
            # if mode_switch_frames:
            #     best_frame = None
            #     prev_dist = 100.0
            #     print('Running ModeSwitch collision check...')
            #     for obj in mode_switch_frames:
            #         dist = -1 * C.eval(ry.FS.negDistance, [goal_grasp.name, obj])[0][0]
            #         print('frame:', obj, " dist: ", dist) 
            #         if dist < prev_dist:
            #             prev_dist = dist
            #             best_frame = obj
            #             print('best frame:', best_frame, " dist: ", dist)    
            #     # ways.komo.addModeSwitch([1., 4.], ry.SY.stable, ["l_gripper", best_frame], True)
            #     ways.komo.addModeSwitch([1., -1.], ry.SY.stable, ["l_gripper", best_frame], True)

        else:
            ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState())
            ways.addObjective([3.], ry.FS.positionDiff, ['l_gripper', 'way3'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
            ways.addObjective([4.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
        #ways.addObjective([2.], ry.FS.poseDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
        ret = ways.solve(0)
        print('grasp costs/feasibilities:', ret) ## this info is a metric for how good/feasible the grasp is kinematically

        if not ret.feasible:
            # print(ways.report(True,plotOverTime=True))
            C.view(False)
            return None, None, None, None, grasps
        if self.vis_config['komo_view']:
            ways.komo.view(True)
    
        motion1 = ways.sub_motion(0)
        motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
        
        ret_1 = motion1.solve(0)
        # if self.vis_config['komo_view']:
        #     motion1.komo.view(True)
        # motion1.view(True)
        if not ret_1.feasible:
            C.view(False)
            return None, None, None, None, grasps
    
        motion2 = ways.sub_motion(1, True,  1e-3, 1e-2)
        # motion2.komo.addModeSwitch([0,1], ry.SY.stable, ["l_gripper", best_frame], True)
        ret_2 = motion2.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
        
        if not ret_2.feasible:
            C.view(False)
            return None, None, None, None, grasps
        
        motion3 = ways.sub_motion(2, accumulated_collisions=False)
        ret_3 = motion3.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
       
        if not ret_3.feasible:
            C.view(False)
            return None, None, None, None, grasps
        
        motion4 = ways.sub_motion(3, accumulated_collisions=False)
        ret_4 = motion4.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
       
        if not ret_4.feasible:
            C.view(False)
            return None, None, None, None, grasps
        if self.vis_config['komo_view']:
            motion2.komo.view(True)
        
        return motion1.path, motion2.path, motion3.path, motion4.path, grasps
    def build_waypoints(self, shake_plan):
        x_range = shake_plan['x_range']
        y_range = shake_plan['y_range']
        z_range = shake_plan['z_range']
        way_c = np.array(shake_plan['center'])

        way_x_1 = way_c - np.array([x_range,0,0])
        way_x_11 = way_c - np.array([x_range/2,0,0])
        way_x_2 = way_c + np.array([x_range,0,0])
        way_x_22 = way_c + np.array([x_range/2,0,0])
        way_y_1 = way_c - np.array([0,y_range,0])
        way_y_11 = way_c - np.array([0,y_range/2,0])
        way_y_2 = way_c + np.array([0,y_range,0])
        way_y_22 = way_c + np.array([0,y_range/2,0])
        way_z_1 = way_c - np.array([0,0,z_range])
        way_z_11 = way_c - np.array([0,0,z_range/2])
        way_z_2 = way_c + np.array([0,0,z_range])
        way_z_22 = way_c + np.array([0,0,z_range/2])
        # return [way_c, way_x_11, way_x_1, way_x_11, 
        #         way_c, way_x_22, way_x_2, way_x_22, 
        #         way_c, way_y_11, way_y_1, way_y_11, 
        #         way_c, way_y_22, way_y_2, way_y_22, 
        #         way_c, way_z_11, way_z_1, way_z_11, 
        #         way_c, way_z_22, way_z_2 ,way_z_22, 
        #         way_c]
        return [way_c, way_x_1, 
                 way_x_2, 
                way_c, way_y_1, 
                way_y_2, 
                way_c, way_z_1, 
                 way_z_2, 
                way_c]
    
    def grasp_shake_plan(self, C, grasps, boundary_points=None, shake_plan=None, VIEW=False):
        waypoints = self.build_waypoints(shake_plan) 
        # grasp = self.policy.get_optimal_grasp(grasps, boundary_points )
        grasp,_ = self.policy.get_boundary_filtered_grasp(grasps, boundary_points )
        if grasp is None:
            return None
        C.addFrame('boundary', 'topCamera').setPointCloud(boundary_points, [0,250,0])
        C.view(VIEW)
        grasp_goal = C.addFrame('grasp','topCamera' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp['translation']).setRelativeRotationMatrix(grasp["rotation"])
        quat_trafo = get_model_quat_offset(self.MODEL)
        grasp_offset = get_model_grasp_offset(self.MODEL)
        way1 = C.addFrame('pregrasp').setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
        way2 = C.addFrame('way0', 'pregrasp').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp['depth']-grasp_offset])
        ways = []
        ways.append(way1)
        ways.append(way2)
        way_strings=[]
        for i, way in enumerate(waypoints):
            way_strings.append(f'way{i+1}')
            ways.append(C.addFrame(f'way{i+1}', f'way{i}').setShape(ry.ST.marker, [.1]).setPosition(way).setQuaternion(getQuaternionFromRotation(0,0,90)))
        C.view(VIEW)
        ways = ry.KOMO_ManipulationHelper()
        ways.setup_sequence(C, len(waypoints)+1, 1e-2, 1e-1,True,True, False)
        
        if ry.__version__ == '0.2.9.dev2':
            ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way0'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
           
            for i , way_string in enumerate(way_strings):
                ways.komo.addObjective([i+2], ry.FS.poseDiff, ['l_gripper', way_string], ry.OT.eq, scale=[1e1])
                if i < len(way_strings)-1:
                    
                    delta = C.getFrame(way_strings[i+1]).getPosition() - C.getFrame(way_string).getPosition()
                    delta /= np.linalg.norm(delta)
                    mat = np.eye(3) - np.outer(delta, delta)
                   
                    ways.komo.addObjective([i+2, i+3], ry.FS.positionDiff, ['l_gripper', way_strings[i]], ry.OT.eq, mat) 
            
        else:
            ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way0'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
           

            for i , way_string in enumerate(way_strings):
                
                ways.komo.addObjective([i+2], ry.FS.poseDiff, ['l_gripper', way_string], ry.OT.eq, scale=[1e1])
                
        ret = ways.solve(0)
        print('grasp costs/feasibilities:', ret) ## this info is a metric for how good/feasible the grasp is kinematically
        if self.vis_config['komo_view']:
            ways.komo.view(True)
        
        if not ret.feasible:
            
            
            C.view(False)
            return None
        paths = []
        motion1 = ways.sub_motion(0)
        motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
        ret = motion1.solve(0)
        
        if not ret.feasible:
            
            C.view(False)
            return None
        paths.append(motion1.path)
        for i in range(1,len(waypoints)+1):
            motion = ways.sub_motion(i)
            
            
            ret = motion.solve(0)
            if not ret.feasible:
                
                C.view(False)
                return None
            paths.append(motion.path)
            
    
        return paths
    
      
    def execute_table_clear(self,C, bot, path1, path2,path3,path4):
        
        print('execute pick')
        if self.mode=="real":
            bot.gripperMove(ry.ArgWord._left, width=0.079) #fast closing
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        bot.move(path1, [self.botop_config['time_approach_motion']])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
        print('approach done')
        if self.mode=="real":
            bot.gripperClose(ry.ArgWord._left) #fast closing
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        else:
   
            bot.gripperMove(ry.ArgWord._left, 0.0, .9)
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
            print('gripper closed')
            
        bot.move(path2, [self.botop_config['time_upward_motion']]) #fast upward motion
        while bot.getTimeToEnd()>0:
            bot.sync(C, .1)
        print('moved up')

        bot.move(path3, [self.botop_config['time_upward_motion']]) #fast upward motion
        while bot.getTimeToEnd()>0:
            bot.sync(C, .1)
        return True
    
    def sim_execute_table_clears(self, sim:Simulator, path1, path2,path3):
        sim.run_trajectory(path1)
        sim.close_gripper()
        sim.run_trajectory(path2, 3)
        sim.run_trajectory(path3, 3)
        
    def sim_execute_table_drop(self, sim:Simulator, path4):
        sim.open_gripper()
        sim.run_trajectory(path4)   

    def sim_execute_pick(self, sim:Simulator, path1, path2):
        sim.run_trajectory(path1)
        sim.close_gripper()
        sim.run_trajectory(path2)

    def execute_table_drop(self,C, bot, path4):
        
    
        bot.gripperMove(ry._left, .0791, .5) #normal opening
        while not bot.gripperDone(ry._left):
            bot.sync(C, .1)
        
        bot.move(path4, [3]) #homing 
        while bot.getTimeToEnd()>0:
            bot.sync(C, .1)
        return True
    
    def sim_execute_grasp(self, sim:Simulator, paths):
        sim.run_trajectory(paths[0])
        sim.close_gripper()
        
        return True
    def sim_execute_gripper_open(self, sim:Simulator):
        
        sim.open_gripper()
        
        return True
    def sim_execute_shake(self, sim:Simulator, paths):
        for path in paths[1:]:
            sim.run_trajectory(path)
            
        
            
        return True
    
    def execute_grasp_shake(self,C, bot, paths):
    
        # bot.gripperMove(ry.ArgWord._left, +1., .5) #normal opening
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        bot.move(paths[0], [self.botop_config['time_approach_motion']])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

        if self.mode=="real":
            bot.gripperClose(ry.ArgWord._left) #fast closing
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        else:
   
            bot.gripperMove(ry.ArgWord._left, 0.0, .9)
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)

        for path in paths[1:]:     
            bot.move(path, [1])
            while bot.getTimeToEnd()>0:
                bot.sync(C, .1)
      
        return True
    
    def execute_grasp(self,C, bot, paths):
        bot.move(paths[0], [self.botop_config['time_approach_motion']])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

        if self.mode=="real":
            bot.gripperClose(ry.ArgWord._left) #fast closing
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        else:
   
            bot.gripperMove(ry.ArgWord._left, 0.0, .9)
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
    def execute_shake(self,C, bot, paths):

        for path in paths[1:]:     
            bot.move(path, [2]) #fast upward motion
            while bot.getTimeToEnd()>0:
                bot.sync(C, .1)

    def execute_pick(self,C, bot, path1, path2):
    
        # bot.gripperMove(ry.ArgWord._left, +1., .5) #normal opening
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        print('execute pick')
        bot.move(path1, [self.botop_config['time_approach_motion']])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
        print('approach done')
        if self.mode=="real":
            bot.gripperClose(ry.ArgWord._left) #fast closing
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        else:
   
            bot.gripperMove(ry.ArgWord._left, 0.0, .9)
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
            print('gripper closed')
            
        bot.move(path2, [self.botop_config['time_upward_motion']]) #fast upward motion
        while bot.getTimeToEnd()>0:
            bot.sync(C, .1)
        print('moved up')
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
    
        # for t in range(5): #wait a sec
            # bot.sync(C, .1)
    
        
        
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=True, forGripper=True)
    
        # for t in range(5):
            # bot.sync(C, .1)
        # return True
    def execute_drop(self,C, bot):
    
        # bot.gripperMove(ry.ArgWord._left, +1., .5) #normal opening
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        # bot.gripperMove(ry._left, 1.0, .5) #normal opening
        # while not bot.gripperDone(ry._left):
        #     bot.sync(C, .1)
        bot.gripperMove(ry.ArgWord._left, 1.0, .8)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)

    def execute(self, C, bot, path1, path2, grasp_width):
    
        # bot.gripperMove(ry.ArgWord._left, +1., .5) #normal opening
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        bot.move(path1, [self.botop_config['time_approach_motion']])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

        if self.mode=="real":
            bot.gripperClose(ry.ArgWord._left) #fast closing
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        else:
   
            bot.gripperMove(ry.ArgWord._left, 0.0, .5)
            bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
            
        bot.move(path2, [3]) #fast upward motion
        while bot.getTimeToEnd()>0:
            bot.sync(C, .1)
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
    
        # for t in range(5): #wait a sec
            # bot.sync(C, .1)
    
        bot.gripperMove(ry._left, .07, .5) #normal opening
        while not bot.gripperDone(ry._left):
            bot.sync(C, .1)
        
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=True, forGripper=True)
    
        # for t in range(5):
            # bot.sync(C, .1)
        return True
    def evaluate_grasp_shake(self,C:ry.Config, frame,pre_shake_offset, threshold=0.1):
        time.sleep(2) # wait for the object to settle
        object_frame = C.getFrame(frame[0]).getPosition()
        gripper_mesh = C.getFrame('l_gripper').getPosition()
        metric = np.linalg.norm(np.abs(object_frame-gripper_mesh))
        if metric < threshold:
            print('Grasp was successful')
            self.log.log_successful_grasps(1)
            self.log.log_inhand_movement(pre_shake_offset-metric)
            return True
        else:
            print('Grasp was not successful')
            self.log.log_successful_grasps(0)
            return False 
        return 0
    def evaluate_train_eval_grasp(self,C:ry.Config, frame, threshold=0.1):
        time.sleep(2) # wait for the object to settle
        object_frame = C.getFrame(frame[0]).getPosition()
        gripper_mesh = C.getFrame('l_gripper').getPosition()
        metric = np.linalg.norm(object_frame-gripper_mesh)
        if metric < threshold:
            print('Grasp was successful')
            self.log.log_successful_grasps(1)
            return True
        else:
            print('Grasp was not successful')
            self.log.log_successful_grasps(0)
            return False 
        
    def evaluate_pick_drop_grasp(self,C:ry.Config, frame, threshold=0.1):
        print('evaluate pick drop grasp')
        time.sleep(2) # wait for the object to settle
        object_frame = C.getFrame(frame[0]).getPosition()
        gripper_mesh = C.getFrame('l_gripper').getPosition()
        metric = np.linalg.norm(object_frame-gripper_mesh)
        if metric < threshold:
            print('Grasp was successful')
            self.log.log_successful_grasps(1)
            return True
        else:
            print('Grasp was not successful')
            self.log.log_successful_grasps(0)
            return False 
        
    def evaluate_table_clear_grasp(self,C:ry.Config, object_frames, threshold=0.15):
        new_object_frames = object_frames
        # drop_frame = C.addFrame('drop_frame').setShape(ry.ST.marker, [.1]).setPosition([drop_position[0], drop_position[1],0.6])
        gripper = C.getFrame('l_gripper').getPosition()
        remove_frame = None
        for i, object_frame_name in enumerate(object_frames):
            object_frame = C.getFrame(object_frame_name).getPosition()
            metric = np.linalg.norm(object_frame-gripper)
            print('metric:', metric)
            if metric < threshold:
                print('Grasp was successful')
                self.log.log_successful_grasps(1)
                remove_frame = object_frame_name
                new_object_frames.pop(i)
                return new_object_frames, remove_frame
        print('Grasp was not successful')
        self.log.log_successful_grasps(0)
        # C.delFrame('drop_frame')
        return new_object_frames, remove_frame
    
    def get_komo_path(self,C:ry.Config, grasp_rotation, grasp_translation, grasp_depth):
        # grasp_goal = C.addFrame('grasp','realsense_cam_trans' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)
        grasp_goal = C.addFrame('grasp','topCamera' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)
    
        quat_trafo = get_model_quat_offset(self.MODEL)
        way1 = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
        way2 = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp_depth])
        
    
        komo = ry.KOMO(C,phases=2,slicesPerPhase=1, kOrder=2, enableCollisions=True) 
    
        komo.addControlObjective([], 0, 1e-1)
        komo.addControlObjective([], 1, 1e-1)
        komo.addControlObjective([], 2, 1e1)
        """
        komo.addObjective([2.,endphase], ry.FS.angularVel, ["l_gripper"], ry.OT.eq, [1e1])
        komo.addObjective([1], ry.FS.positionDiff, ["l_gripper", 'way1'], ry.OT.eq, [1e1])
        komo.addObjective([2.], ry.FS.positionDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
        """
        komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq)
        komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq)
        komo.addObjective([1], ry.FS.poseDiff, ["l_gripper", 'way1'], ry.OT.eq, [1e1])
        komo.addObjective([2.], ry.FS.poseDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
        #Ensure path between way1 and way2 is on straight line
        delta = C.getFrame('way2').getPosition() - C.getFrame('way1').getPosition()
        delta /= np.linalg.norm(delta)
        mat = np.eye(3) - np.outer(delta, delta)
        komo.addObjective([1, 2], ry.FS.positionDiff, ['l_gripper', 'way1'], ry.OT.eq, mat) 
    
    
        ret = ry.NLP_Solver() \
            .setProblem(komo.nlp()) \
            .setOptions(stopTolerance=1e-2, verbose=4 ) \
            .solve()
        # komo.view(True)
        print(ret)
        komo.set_viewer(C.get_viewer())
        komo.report(True)
        path = komo.getPath()
        back_path = np.concatenate([path[0], C.getJointState()]) .reshape([2, C.getJointDimension()])
        #komo.view(True, 'these are the joint space waypoints,\n which are used as control points of the BotOp spline execution')
        return path, back_path
    
    def robot_grasp(self, C:ry.Config,bot,  path, back_path,grasp_width):
        bot.home(C)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
        # open gripper
        bot.gripperMove(ry.ArgWord._left, +1., .5)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        # send a spline for execution, and wait til it's done
        bot.move(path, [3.])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
        # close gripper
        bot.gripperClose(ry.ArgWord._left,grasp_width, .5) #Real robot
       
        # bot.gripperClose(ry.ArgWord._left, .5)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        # send a spline for execution, and wait til it's done
        bot.move(back_path, [3]) #very fast upward motion!
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)
        # open gripper
        bot.gripperMove(ry.ArgWord._left, +1., .5)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
    
        # wait for keypress
        bot.sync(C, 2)
        bot.wait(C, forKeyPressed=False, forTimeToEnd=False)
    
    def opti_track_calibrate(self, C:ry.Config):
        #Gripper
        #TODO 
        #- take offset between gripper marker frame and gripper into account
        print(C.getFrameNames())
        opti_gripper_frame = C.addFrame('panda_marker_frame')
        opti_gripper_quat = opti_gripper_frame.getQuaternion()
        opti_gripper_pos = opti_gripper_frame.getPosition()
        print(opti_gripper_pos)
        # align with optitrack marker frame with gripper frame 
        # Rotation 
        opti_gripper_quat_transform = getQuaternionFromRotation(180,0,90) # not accurate, fix with relative quats
        # Translation
    
        gripper_pose_I = C.getFrame('l_gripper').getTransform()
        gripper_offset = np.array([0, -0.020855-0.0095, 0.06253]) # CAD measurements
    
        offset_gripper_pose = C.addFrame('l_offset_gripper', 'l_gripper').setRelativePosition(gripper_offset).setShape(ry.ST.marker, [0.1]).getTransform()
        opti_gripper_trans = offset_gripper_pose[:3,3]
    
        opti_gripper = C.addFrame('panda_marker_frame_trans').setShape(ry.ST.marker, [.1]).setPosition(opti_gripper_pos+(opti_gripper_trans-opti_gripper_pos)).setQuaternion(QuaternionProduct(opti_gripper_quat,opti_gripper_quat_transform ))
        print(opti_gripper.getPosition())
    
        #Camera
        # TODO
        # take offset between marker frame and camera base / image plane frame 
        cam = C.addFrame("realsense_cam")
        opti_cam_quat_transform = getQuaternionFromRotation(180,3,90) # offset in y direction
        opti_cam_quat = cam.getQuaternion()
        opti_cam_pos = cam.getPosition() #+ camera_offset
        cam_trans =  C.addFrame("realsense_cam_trans","realsense_cam").setShape(ry.ST.marker, [.1]).setPosition(opti_cam_pos+(opti_gripper_trans-opti_gripper_pos)).setQuaternion(QuaternionProduct(opti_cam_quat,opti_cam_quat_transform ))
        # adjust for offset 
        camera_baseframe_offset = np.array([0,0.03862,0.032])
        camera_pclcenter_offset = np.array([0.025,0.0  ,0.005])
    
        cam_trans.setRelativePosition(cam_trans.getRelativePosition()-camera_baseframe_offset+camera_pclcenter_offset)#-camera_offset)
    
    def predict_grasp_pose(self, pcl,reject_boundary_grasps=True, visualize=False, save_to_file=False):
        
        if not reject_boundary_grasps:
            boundary=None
        else:
            boundary = remove_boundary_points(points)
            print('rejecting boundary grasps')
        grasps, _ = request_card_processing(MODEL,pcloud, boundary , verbose=0)
        if visualize:
            homogenous_transforms = []
            scores = []
            for g in grasps:
                Rot = g['rotation']
                trans = g['translation']
                homogenous_transforms.append(np.block([[Rot, trans[...,None]], [np.zeros((1, 3)), 1]]))
                scores.append(g['score'])
        
            
            visualize_cgn_grasps( pcloud, {"0":homogenous_transforms},{"0":scores} , render_panda_gripper=True)
        
        if save_to_file:
            homogenous_transforms = []
            scores = []
            for g in grasps:
                Rot = g['rotation']
                trans = g['translation']
                homogenous_transforms.append(np.block([[Rot, trans[...,None]], [np.zeros((1, 3)), 1]]))
                scores.append(g['score'])
            print("writing file with predicted grasps ...")
            np.savez("/home/raphael/grasp_prediction/predicted_grasps/grasps.npz", homogenous_transforms, scores)
        grasps_found=True
        # print(self.policy.get_optimal_grasp(grasps))
        if len(grasps) !=0:
            grasps_found = True
            grasp_rotation = grasps[0]['rotation']
            grasp_translation = grasps[0]['translation']
            grasp_depth = grasps[0]['depth'] if grasps[0]['depth'] is not None else 0.0
            grasp_width = grasps[0]['width'] if grasps[0]['width'] is not None else 0.0
            return grasps_found, grasp_rotation, grasp_translation, grasp_depth, grasp_width
        else:
            grasps_found=False
            return grasps_found, None, None, None, None
