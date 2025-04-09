import robotic as ry
import os, sys
GRASP_SHAKE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_DIR = os.path.dirname(GRASP_SHAKE_DIR)
MODEL_DIR = os.path.join(EXPERIMENT_DIR, "models")
DATA_PATH = os.path.join(EXPERIMENT_DIR, "shapenet/models")
sys.path.append(EXPERIMENT_DIR)

from utils.simulator import Simulator


C = ry.Config()
C.addFile(ry.raiPath('../rai-robotModels/scenarios/pandaSingle.g'))
C.addFrame('way'). setShape(ry.ST.marker, [.1]) .setPosition([.1, .2, 1.])

komo = ry.KOMO(C, 1, 1, 0, False)
komo.addControlObjective([], 0, 1e-1)
komo.addObjective([1], ry.FS.positionDiff, ['l_gripper', 'way'], ry.OT.eq, [1e1])

ret = ry.NLP_Solver(komo.nlp(), verbose=0 ) .solve()
print('solver return:', ret)
path = komo.getPath()
print('size of path:', path.shape)

# bot = ry.BotOp(C, useRealRobot=False)
# bot.moveTo(path[-1])

# while bot.getTimeToEnd()>0:
#     bot.sync(C, .1)

Sim = Simulator(C, engine=ry.SimulationEngine.physx, verbose=0)
Sim.run_trajectory(path, n_steps=1, real_time=False)

print(C.eval(ry.FS.position, ['l_gripper'])[0])