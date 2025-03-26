

import numpy as np
import robotic as ry
from utils.utils import *
grasp_policies = {"boundary_grasps" : True, "kinematic_cost": True, "target_mask":True}
import time

class GraspPolicy:
    def __init__(self,C:ry.Config, grasp_policies : dict, model: int):
        self.grasp_policies = grasp_policies
        self.C = C
        self.MODEL = model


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
    
    def compute_boundary_grasps(self, grasps:np.ndarray) -> np.ndarray:
        pass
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
                grasp_goal = self.C.addFrame(grasp_str,'realsense_cam_trans' ).setShape(ry.ST.marker, [.1]).setRelativePosition(grasp_translation).setRelativeRotationMatrix(grasp_rotation)

                quat_trafo = get_model_quat_offset(self.MODEL)
                pre_grasp = 'way_' + str(i)
                final_grasp = 'way_' + str(i+1)

                way1 = self.C.addFrame(pre_grasp).setShape(ry.ST.marker, [.1]).setQuaternion(QuaternionProduct(grasp_goal.getQuaternion(),quat_trafo)).setPosition(grasp_goal.getPosition())
                way2 = self.C.addFrame(final_grasp, pre_grasp).setShape(ry.ST.marker, [.1]).setRelativePosition([0, 0, -grasp_depth])

                ways = ry.KOMO_ManipulationHelper()
                ways.setup_sequence(self.C, 2, 1e-2, 1e-1,True,True, False)
                #ways.grasp_box(1., 'l_gripper', 'obj', 'l_palm', 'x', .02)
                ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', final_grasp], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
                ways.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=self.C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
                #ways.addObjective([2.], ry.FS.poseDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
                ret = ways.solve(0)
                print(ret)
                eq = ret.eq
                ineq = ret.ineq
                sos = ret.sos
                total_cost = eq + ineq + sos
                kinematic_costs.append(total_cost)
                i=i+1
        return kinematic_costs

    def get_optimal_grasp(self, grasps:np.ndarray):
        
        return self.build_grasp_policies(grasps)
        
class GraspPlanner:
    def __init__(self, C:ry.Config, MODEL, mode="sim"):
        grasp_policies = {"boundary_grasps" : False, "kinematic_cost": True, "target_mask":False}
        self.policy = GraspPolicy(C, grasp_policies, MODEL)
        self.MODEL = MODEL
        self.mode = mode
    def plan(self, C,grasp_rotation, grasp_translation, grasp_depth):
        
        ways = ry.KOMO_ManipulationHelper()
        ways.setup_sequence(C, 2, 1e-2, 1e-1,False,True, False)
        #ways.grasp_box(1., 'l_gripper', 'obj', 'l_palm', 'x', .02)
        
        
        ways.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
        ways.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
        #ways.addObjective([2.], ry.FS.poseDiff, ["l_gripper", 'way2'], ry.OT.eq, [1e1])
        ret = ways.solve(0)
        print('grasp costs/feasibilities:', ret) ## this info is a metric for how good/feasible the grasp is kinematically
        # ways.view(True)
        if not ret.feasible:
            print(ways.report(True,plotOverTime=True))
            
            C.view(True)
            return None, None
    
        motion1 = ways.sub_motion(0)
        motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
        ret = motion1.solve(0)
        # motion1.view(True)
        if not ret.feasible:
            print(ways.report(True,plotOverTime=True))
            C.view(True)
            return None, None
    
        motion2 = ways.sub_motion(1)
        ret = motion2.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
        # motion2.view(True)
        if not ret.feasible:
            print(ways.report(True,plotOverTime=True))
            C.view(True)
            return None, None
    
        return motion1.path, motion2.path
    
    def execute(self,C, bot, path1, path2, grasp_width):
    
        # bot.gripperMove(ry.ArgWord._left, +1., .5) #normal opening
        # bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
    
        bot.move(path1, [3])
        bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

        # if self.mode=="real":
        #     bot.gripperClose(ry.ArgWord._left) #fast closing
        #     bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        # else:
        bot.gripperClose(ry._left) #fast closing#normal opening
        # bot.gripperClose(ry.ArgWord._left,grasp_width, .5) #Real robot
        while not bot.gripperDone(ry._left):
            bot.sync(C, .1)
        
    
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
    
        opti_gripper = C.addFrame('panda_marker_frame_trans').setShape(ry.ST.marker, [.1]).setPosition(opti_gripper_pos+(opti_gripper_trans-opti_gripper_pos)).setQuaternion(quaternionProduct(opti_gripper_quat,opti_gripper_quat_transform ))
        print(opti_gripper.getPosition())
    
        #Camera
        # TODO
        # take offset between marker frame and camera base / image plane frame 
        cam = C.addFrame("realsense_cam")
        opti_cam_quat_transform = getQuaternionFromRotation(180,3,90) # offset in y direction
        opti_cam_quat = cam.getQuaternion()
        opti_cam_pos = cam.getPosition() #+ camera_offset
        cam_trans =  C.addFrame("realsense_cam_trans","realsense_cam").setShape(ry.ST.marker, [.1]).setPosition(opti_cam_pos+(opti_gripper_trans-opti_gripper_pos)).setQuaternion(quaternionProduct(opti_cam_quat,opti_cam_quat_transform ))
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
