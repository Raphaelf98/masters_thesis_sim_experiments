import time
import robotic as ry
from robotic import SimulationEngine
REAL_TIME_SIM = False


def main():

    C = ry.Config()
    C.addFile(ry.raiPath("../rai-robotModels/scenarios/pandaSingle.g"))
    
    C.addFrame("box") \
        .setShape(ry.ST.ssBox, [.06, .06, .06, .001]) \
        .setPosition([0., .4, .68]) \
        .setColor([1., 0., 0.]) \
        .setContact(1) \
        .setMass(0.1)

    # C.view(True)

    qHome = C.getJointState()

    komo = ry.KOMO()
    komo.setConfig(C, True)
    komo.setTiming(2, 32, 3, 2)

    komo.addObjective([], ry.FS.accumulatedCollisions, [], ry.OT.eq, [1e0])
    komo.addObjective([], ry.FS.jointLimits, [], ry.OT.ineq, [1e0])

    komo.addControlObjective([], 0, 1e-1)
    komo.addControlObjective([], 1, 1e-1)
    komo.addControlObjective([], 2, 1e-1)

    komo.addObjective([1.], ry.FS.positionDiff, ["l_gripper", "box"], ry.OT.eq, [1e0])
    komo.addObjective([1.], ry.FS.vectorZ, ["l_gripper"], ry.OT.eq, [1e0], [0., 0., 1.])
    komo.addObjective([1.], ry.FS.vectorX, ["l_gripper"], ry.OT.eq, [1e0], [1., 0., 0.])
    
    komo.addObjective([2.], ry.FS.qItself, [], ry.OT.eq, [1e0], qHome)

    sol = ry.NLP_Solver()
    sol.setProblem(komo.nlp())
    # sol.setOptions(damping=1e-1, verbose=0, stopTolerance=1e-3, lambdaMax=100., stopInners=20, stopEvals=200)
    ret = sol.solve()

    if not ret.feasible:
        print("Path not feasible!")
        exit()
    
    komo.view_play()
    path = komo.getPath()

    # bot = ry.BotOp(C, False)

    # bot.move(path[:32], [1.])
    # while bot.getTimeToEnd() > 0.:
    #     bot.sync(C)

    # # bot.gripperMove(ry._left, 0)
    # bot.gripperClose(ry._left)
    # while not bot.gripperDone(ry._left):
    #     bot.sync(C)
    
    # bot.move(path[32:], [1.])
    # while bot.getTimeToEnd() > 0.:
    #     bot.sync(C)

    engine = ry.SimulationEngine.physx
    sim = ry.Simulation(C, engine, verbose=0)
    init_state = sim.getState()
    tau = 5e-3
    times = 1.

    # Reset the simulation and the configuration.
    # Note: has to be in this specific order because spline has to be for reset state
    sim.setState(*init_state)
    sim.resetSplineRef()

    sim_steps = int(times // tau)

    sim.setSplineRef(path=path[:32], times=[times])
    for _ in range(1, sim_steps + 1):
        sim.step([], tau, ry.ControlMode.spline)
        if REAL_TIME_SIM:
            time.sleep(tau)
            C.view()

    # sim.moveGripper("l_gripper", 0.0)
    sim.closeGripper("l_gripper")
    for _ in range(300):
        sim.step([], tau, ry.ControlMode.spline)
        if REAL_TIME_SIM:
            time.sleep(tau)
            C.view()

    sim.setSplineRef(path=path[32:], times=[times])
    for _ in range(1, sim_steps + 1):
        sim.step([], tau, ry.ControlMode.spline)
        if REAL_TIME_SIM:
            time.sleep(tau)
            C.view()
            

if __name__ == "__main__":
    main()