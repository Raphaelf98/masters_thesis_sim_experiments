# # pip install robotic
# #  details: https://github.com/MarcToussaint/robotic

# # download models:
# # curl -o shapenetModels.zip https://tubcloud.tu-berlin.de/s/r96oXEboEeozyMw/download
# # unzip shapenetModels.zip

import numpy as np
import robotic as ry

# print(ry.compiled())
# C = ry.Config()
# def displayPcl(pcl: np.ndarray) -> None:
   
#     C.addFrame('pcl') \
#         .setPosition([0,0,1]) \
#         .setPointCloud(pcl, [255,0,0])
#     C.view(True, 'displayPcl method')

# def display_grasp(pose: np.ndarray) -> None:
#     """
#     Render the CGN grasps stored in a file.
#     """    
#     C = ry.Config()

#     C.addFrame('pcl') \
#         .setPosition([0,0,1]) \
#         .setPointCloud(pcl, [255,0,0])

#     C.addFrame('grasp') \
#         .setShape(ry.ST.marker, [.3]) \
#         .setPosition(pose[0:3]) \
#         .setQuaternion(pose[3:7])

#     C.addFile(ry.raiPath('scenarios/pandaFloatingGripper.g'))

#     C.getFrame('gripper_base') \
#         .setPosition(pose[0:3]) \
#         .setQuaternion(pose[3:7])
    
#     C.view(True, 'CGN grasp')

# ### low-level interface

# # Shapes for which grasps are generated with CGN
# shape = 3

# # Grasp pose detected by CGN
# # The grasps already contain a position offset (pos[2] += 1.)
# # and a rotation offset (around z axis by pi/2)
# pos = [-0.0624672,  -0.09728027,  0.8072504-1.]
# quat = [0.64061303, -0.50143892,  0.3584158, 0.45794331]

# # Setting manually for now
# pos = [-0.,  0.03,  0.] # This position works

# pose = np.concatenate([pos, quat])
# SG = ry.DataGen.ShapenetGrasps()
# SG.setOptions()

# print(f'Grasps for shape {shape}')
# SG.loadObject(shape=shape, rndPose=False)
# SG.getConfig().view(True, 'after obj loaded')

# SG.setGraspPose(pose)
# SG.getConfig().view(True, 'after gripper pose set')

# f = SG.getConfig().getFrame('gripper')
# print('gripper pose:', f.getRelativePose(), f.getRelativeTransform())
# # USE INSTEAD: f.setRelativeRotationMatrix()
# f.setRelativePosition(pos).setRelativeQuaternion(quat)

# SG.getConfig().view(True, 'after gripper pose fixed by Sayantan')

# # Evaluate
# scores = SG.evaluateGrasp()
# print(f'valid: {min(scores)>0.}\n  scores: {scores}\n')
# SG.getConfig().view(True, 'after evaluation')
C = ry.Config()
# ry.params_add(PHYSIX )
ry.params_add({
'physx/angularDamping': 0.1,
'physx/defaultFriction': 3.,  #reduce -> slip
'physx/defaultRestitution': .7, #quit bouncy
'physx/motorKp': 1000.,
'physx/motorKd': 100.,
'botsim/hyperSpeed': 1.,
'botsim/verbose': 4}) #1 to see simulation display (not
# ry.params_add(BOTSIM)
# planner = GraspPlanner(C,CONFIG, log=experiment_log, MODEL=MODEL) 

C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))
bot = ry.BotOp(C, useRealRobot=False)
C.view(True)