import numpy as np
import robotic as ry


C = ry.Config()
C.addFile(ry.raiPath('./scenarios/pandaSingle.g'))
C.view(False, 'this is your workspace data structure C -- NOT THE SIMULTATION')
bot = ry.BotOp(C, useRealRobot=True)
bot.sync(C)

target_position = C.getFrame('l_gripper').getPosition()
target_rotation = C.getFrame('l_gripper').getQuaternion()

print(target_position,target_rotation)