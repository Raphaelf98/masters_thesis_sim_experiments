import robotic as ry
import numpy as np



C = ry.Config()
C.addFile(ry.raiPath('scenarios/pandaSingleTopFrontCam.g'))

bot = ry.BotOp(C, useRealRobot=False)
bot.sync(C, 2)

C.view(True)
bot.home(C)
print(C.getFrame("l_gripper").getPosition())
print(C.getFrame("l_gripper").getQuaternion())

home_position = [-2.75493493e-14,  2.76250688e-01,  1.26678344e+00]
home_quaternion = [-0.77559594, -0.19804216,  0.14828359, -0.58072559]