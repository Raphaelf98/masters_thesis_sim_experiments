# BUGS
- GSNet: Check gripper depth, potentially lead to collisions
- TF_CGN gripper_openings for object speaker
- Shapenet: Object Idcs, update scaling of mass and inertia matrix
- subprocesses in inference_server.py die silently 
# TO IMPLEMENT
- pick_drop: loop logic and logging
    - evaluation: how many successful pick and drops before stopping criterion is met.
    - if object falls out of fov of camera -> retry exp with different seed?
    - count how many successful pickups -> success if obj remains in hand after 2s (train_val_evaluation)
- grasp_shake: implement with remote inference
- table_clear: ""
- ShapenetBuilder: mesh function, inertia, implement Marc's suggestions
- PARAMETERS: Collect duplicates
# thesis_experiments

# install 
# environment
Copy *.g file to ../robotic/rai-robotModels/scenarios  