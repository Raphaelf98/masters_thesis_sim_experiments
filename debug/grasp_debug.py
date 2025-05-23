# import robotic as ry
# import numpy as np
# import pickle
# import sys 

# import os
# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from simulator import Simulator

# SIM = True
# PROBLEM = "COLLISION"
# # PROBLEM = "OSCILLATION"





# print(f'{ry.compiled()} Version {ry.__version__}')

# def set_ry_params(PHYSIX, BOTSIM):
#     ry.params_clear()
#     ry.params_add(PHYSIX)
#     ry.params_add(BOTSIM)
#     ry.params_print()
# config = {
#     "PHYSX": {
#         "angularDamping": 0.1,
#         "defaultFriction": 1.0,       # reduce → slip
#         "defaultRestitution": 0.3,    
#         "motorKp": 1000.0,
#         "motorKd": 100.0,
#         "gripperKp": 1000.0,          # reduce → slip
#         "gripperKd": 100.0,
#     },
#     "BOTSIM": {
#         "verbose": 4
#     }
# }
# PHYSX = config['PHYSX']
# BOTSIM = config['BOTSIM']

# set_ry_params(PHYSX, BOTSIM)

# C = ry.Config()
# C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
# # bot = ry.BotOp(C, useRealRobot=False)
# # bot.sync(C, 2)
# C.view(True)
# if PROBLEM == "SLIP":
#     file_grasp = "debug/debug_grasp_slip.pkl"
#     file_scene = "debug/debug_scene_slip.pkl"

# elif PROBLEM == "OSCILLATION":
#     file_grasp = "debug/debug_grasp_osc.pkl"
#     file_scene = "debug/debug_scene_osc.pkl"

# elif PROBLEM == "COLLISION":
#     file_grasp = "debug/debug_grasp.pkl"
#     file_scene = "debug/debug_scene.pkl"   
# with open(file_scene, "rb") as f:
#     scene = pickle.load(f)

# with open(file_grasp, "rb") as f:
#     grasp = pickle.load(f)  

    
# def table_clear_plan( C, grasp, frames):

    
#     pre_grasp = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(grasp['pre_grasp']["quat"]).setPosition(grasp['pre_grasp']["position"])
    
#     goal_grasp = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition(grasp["grasp"]['rel_position'])
    
#     way3 = C.addFrame('way3', 'way2').setShape(ry.ST.marker, [.1]).setPosition(grasp["drop"]['position']).setQuaternion(grasp["drop"]['quat'])
    
  
#     C.view(True)
#     ways = ry.KOMO_ManipulationHelper()
#     ways.setup_sequence(C, 4, 1e-2, 1e-1,True,True, False)
#     #ways.grasp_box(1., 'l_gripper', 'obj', 'l_palm', 'x', .02)
    
#     ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
#     ways.komo.addObjective([2.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState())
#     ways.komo.addObjective([3.], ry.FS.positionDiff, ['l_gripper', 'way3'], ry.OT.eq, scale=[1e1]) ## impose a constraint to reach a predefined grasp
#     ways.komo.addObjective([4.], ry.FS.jointState, [], ry.OT.eq, scale=[1e1], target=C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
#     ways.komo.view_play()
    
#     best_frame = None
#     prev_dist = 1.0
#     for obj in frames:
#         dist = -1 * C.eval(ry.FS.negDistance, [goal_grasp.name, obj])[0][0]
#         print('best frame:', obj, " dist: ", dist) 
#         if dist < prev_dist:
#             prev_dist = dist
#             best_frame = obj
#             print('best frame:', best_frame, " dist: ", dist)    
#     ways.komo.addModeSwitch([1., 4.], ry.SY.stable, ["l_gripper", best_frame], True)
    
#     ret = ways.solve(0)
#     print('grasp costs/feasibilities:', ret) ## this info is a metric for how good/feasible the grasp is kinematically
    
#     if not ret.feasible:
#         # print(ways.report(True,plotOverTime=True))
#         print('grasp is not feasible')
#         C.view(False)
#         return None, None, None, None

#     motion1 = ways.sub_motion(0)
#     motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
#     ret_1 = motion1.solve(0)
#     # motion1.view(True)
#     if not ret_1.feasible:
#         # print(ways.report(True,plotOverTime=True))
#         print('motion1 is not feasible')
#         C.view(False)
#         return None, None, None, None

#     motion2 = ways.sub_motion(1)
#     motion2.komo.addModeSwitch([0,1], ry.SY.stable, ["l_gripper", best_frame], True)
#     # motion2.approach([0,0.3], 'l_gripper')
#     ret_2 = motion2.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
#     # motion2.view(True)
#     if not ret_2.feasible:
#         # print(ways.report(True,plotOverTime=True))
#         print('motion2 is not feasible')
#         C.view(False)
#         return None, None, None, None
    
#     motion3 = ways.sub_motion(2)
#     ret_3 = motion3.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
#     # motion2.view(True)
#     if not ret_3.feasible:
#         # print(ways.report(True,plotOverTime=True))
#         print('motion3 is not feasible')
#         C.view(False)
#         return None, None, None, None
    
#     motion4 = ways.sub_motion(3)
#     ret_4 = motion4.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
#     # motion2.view(True)
#     if not ret_4.feasible:
#         # print(ways.report(True,plotOverTime=True))
#         print('motion4 is not feasible')
#         C.view(False)
#         return None, None, None, None
    
#     motion2.komo.view(True)
#     return motion1.path, motion2.path, motion3.path, motion4.path

# def execute_table_clear(C, bot, path1, path2, path3, path4):
    
#     bot.gripperMove(ry.ArgWord._left, +1., .5) #normal opening
#     bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
#     bot.move(path1, [3])
 
#     bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

#     bot.gripperMove(ry.ArgWord._left, 0.0,1)
#     bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        
#     bot.move(path2, [3]) #fast upward motion
#     while bot.getTimeToEnd()>0:
#         bot.sync(C, .1)
#     bot.move(path3, [3]) #fast upward motion
#     while bot.getTimeToEnd()>0:
#         bot.sync(C, .1)

#     bot.gripperMove(ry._left, .07, .5) #normal opening
#     while not bot.gripperDone(ry._left):
#         bot.sync(C, .1)
    
#     bot.move(path4, [3]) #homing 
#     while bot.getTimeToEnd()>0:
#         bot.sync(C, .1)
#     return True




# print(len(scene))
# frames = []
# for i, obj in enumerate(scene):
#     f = C.addFrame(f'mesh_{i}')
#     frames.append(f'mesh_{i}')
#     f.setMesh(obj['vertices'], obj['faces'], cvxParts=obj['cvxParts'],colors=obj['colors'])
#     f.setMass(obj['mass'], obj['inertia'])
#     # f.setContact(1)
#     f.setPosition(obj['position'])
#     f.setQuaternion(obj['rotation']) 
#     # 
#     # f.setAttribute('friction',1000)
    
    
#     f.convertDecomposedShapeToChildFrames()
   
# C.view(False)

# plan1,plan2,plan3,plan4 = table_clear_plan(C, grasp, frames)
# if plan1 is None:
#     print('No plan found')
#     C.view(False)
#     exit(0)
# C.view(False)
# if SIM:
#     sim = Simulator(C, cam_frame= C.getFrame("topCamera"))
#     sim.reset()
#     sim.run_trajectory(plan1)
#     sim.close_gripper()
#     sim.run_trajectory(plan2, 3)
#     sim.run_trajectory(plan3, 3)
#     sim.open_gripper()
#     sim.run_trajectory(plan4)   
#     sim.reset()
    
# # execute_table_clear(C, bot, plan1,plan2,plan3,plan4) 

import robotic as ry
import numpy as np
import pickle
import sys 

import os

from simulator import Simulator

SIM = True
PROBLEM = "COLLISION"





print(f'{ry.compiled()} Version {ry.__version__}')

def set_ry_params(PHYSIX, BOTSIM):
    ry.params_clear()
    ry.params_add(PHYSIX)
    ry.params_add(BOTSIM)
    ry.params_print()
config = {
    "PHYSX": {
        "angularDamping": 0.1,
        "defaultFriction": 1.0,       # reduce → slip
        "defaultRestitution": 0.3,    
        "motorKp": 1000.0,
        "motorKd": 100.0,
        "gripperKp": 1000.0,          # reduce → slip
        "gripperKd": 100.0,
    },
    "BOTSIM": {
        "verbose": 4
    }
}
PHYSX = config['PHYSX']
BOTSIM = config['BOTSIM']

set_ry_params(PHYSX, BOTSIM)

C = ry.Config()
C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
# bot = ry.BotOp(C, useRealRobot=False)
# bot.sync(C, 2)
C.view(True)
C.delFrame('panda_collCameraWrist')

file_grasp = "debug_grasp.pkl"
file_scene = "debug_scene.pkl"   
with open(file_scene, "rb") as f:
    scene = pickle.load(f)

with open(file_grasp, "rb") as f:
    grasp = pickle.load(f)  

    
def table_clear_plan( C, grasp, frames):

    
    pre_grasp = C.addFrame('way1').setShape(ry.ST.marker, [.1]).setQuaternion(grasp['pre_grasp']["quat"]).setPosition(grasp['pre_grasp']["position"])
    
    goal_grasp = C.addFrame('way2', 'way1').setShape(ry.ST.marker, [.1]).setRelativePosition(grasp["grasp"]['rel_position'])
    
    way3 = C.addFrame('way3', 'way2').setShape(ry.ST.marker, [.1]).setPosition(grasp["drop"]['position']).setQuaternion(grasp["drop"]['quat'])
    
  
    C.view(True)
    ways = ry.KOMO_ManipulationHelper()
    ways.setup_sequence(C, 4, 1e-1, 1e-2,True,True, False)
    #ways.grasp_box(1., 'l_gripper', 'obj', 'l_palm', 'x', .02)

    q = C.getJointState()
    print('=== joint state:', q)
    
    ways.komo.addObjective([1.], ry.FS.poseDiff, ['l_gripper', 'way2'], ry.OT.sos, scale=[1e1]) ## impose a constraint to reach a predefined grasp
    ways.komo.addObjective([2.], ry.FS.jointState, [], ry.OT.sos, scale=[1e1], target=C.getJointState())
    ways.komo.addObjective([3.], ry.FS.positionDiff, ['l_gripper', 'way3'], ry.OT.sos, scale=[1e1]) ## impose a constraint to reach a predefined grasp
    ways.komo.addObjective([4.], ry.FS.jointState, [], ry.OT.sos, scale=[1e1], target=C.getJointState()) ## impose 'some' constaint also on the 2nd frame, here just lift, later, place with other orientation
    # ways.komo.view_play()
    
    best_frame = None
    prev_dist = 1.0
    for obj in frames:
        dist = -1 * C.eval(ry.FS.negDistance, [goal_grasp.name, obj])[0][0]
        print('best frame:', obj, " dist: ", dist) 
        if dist < prev_dist:
            prev_dist = dist
            best_frame = obj
            print('best frame:', best_frame, " dist: ", dist)    
    ways.komo.addModeSwitch([1., -1.], ry.SY.stable, ["l_gripper", best_frame], True)
    
    ret = ways.solve(2)
    print('grasp costs/feasibilities:', ret) ## this info is a metric for how good/feasible the grasp is kinematically
    
    if not ret.feasible:
        # print(ways.report(True,plotOverTime=True))
        print('grasp is not feasible')
        C.view(False)
        return None, None, None, None

    motion1 = ways.sub_motion(0)
    motion1.approach([.8,1.], 'l_gripper') ## this generates the motion to the first waypoint, with the last 20% constrained to be an 'approach' to the grasp
    ret_1 = motion1.solve(3)
    # motion1.view(True)
    if not ret_1.feasible:
        #print(ways.report(True,plotOverTime=True))
        print('motion1 is not feasible')
        C.view(False)
        return None, None, None, None

    motion2 = ways.sub_motion(1, True, 1e-3, 1e-2)
    # motion2.komo.addModeSwitch([0,1], ry.SY.stable, ["l_gripper", best_frame], True)
    # motion2.approach([0,0.3], 'l_gripper')
    ret_2 = motion2.solve(3)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
    # motion2.view(True)
    if not ret_2.feasible:
        # print(ways.report(True,plotOverTime=True))
        print('motion2 is not feasible')
        C.view(False)
        return None, None, None, None
    
    motion3 = ways.sub_motion(2)
    ret_3 = motion3.solve(3)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
    # motion2.view(True)
    if not ret_3.feasible:
        # print(ways.report(True,plotOverTime=True))
        print('motion3 is not feasible')
        C.view(False)
        return None, None, None, None
    
    motion4 = ways.sub_motion(3)
    ret_4 = motion4.solve(0)  ## no additional constraints at all on the motion between 1st and 2nd waypoint; later: up and down motion
    # motion2.view(True)
    if not ret_4.feasible:
        # print(ways.report(True,plotOverTime=True))
        print('motion4 is not feasible')
        C.view(False)
        return None, None, None, None
    
    # motion2.komo.view(True)
    return motion1.path, motion2.path, motion3.path, motion4.path

def execute_table_clear(C, bot, path1, path2, path3, path4):
    
    bot.gripperMove(ry.ArgWord._left, +1., .5) #normal opening
    bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
    bot.move(path1, [3])
 
    bot.wait(C, forKeyPressed=False, forTimeToEnd=True)

    bot.gripperMove(ry.ArgWord._left, 0.0,1)
    bot.wait(C, forKeyPressed=False, forTimeToEnd=False, forGripper=True)
        
    bot.move(path2, [3]) #fast upward motion
    while bot.getTimeToEnd()>0:
        bot.sync(C, .1)
    bot.move(path3, [3]) #fast upward motion
    while bot.getTimeToEnd()>0:
        bot.sync(C, .1)

    bot.gripperMove(ry._left, .07, .5) #normal opening
    while not bot.gripperDone(ry._left):
        bot.sync(C, .1)
    
    bot.move(path4, [3]) #homing 
    while bot.getTimeToEnd()>0:
        bot.sync(C, .1)
    return True




print(len(scene))
frames = []
for i, obj in enumerate(scene):
    f = C.addFrame(f'mesh_{i}')
    frames.append(f'mesh_{i}')
    f.setMesh(obj['vertices'], obj['faces'], cvxParts=obj['cvxParts'],colors=obj['colors'])
    f.setMass(obj['mass'], obj['inertia'])
    f.setContact(1)
    f.setPosition(obj['position'] + [0,0,.01])
    f.setQuaternion(obj['rotation']) 
    # 
    # f.setAttribute('friction',1000)
    
    
    f.convertDecomposedShapeToChildFrames()
   
C.view(False)

plan1,plan2,plan3,plan4 = table_clear_plan(C, grasp, frames)
if plan1 is None:
    print('No plan found')
    C.view(False)
    exit(0)
C.view(False)
if SIM:
    sim = Simulator(C, cam_frame= C.getFrame("topCamera"))
    sim.reset()
    sim.run_trajectory(plan1)
    sim.close_gripper()
    sim.run_trajectory(plan2, 3)
    sim.run_trajectory(plan3, 3)
    sim.open_gripper()
    sim.run_trajectory(plan4)   
    sim.reset()