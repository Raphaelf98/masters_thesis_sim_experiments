
# Deep learning based grasp evaluation
This is the official experiments tool suite used for conducting my masters' thesis experiments. The suite offers Franka Panda grasp experiments in the [robotic](https://github.com/MarcToussaint/robotic) framework for deep learning based grasp predictors in a simulated environment with ShapaeNet objects. 
For the scope of this thesis [ContactGraspNet](https://github.com/NVlabs/contact_graspnet), [GSNet](https://github.com/rhett-chen/graspness_implementation) and the newly devised [ContactFormer](https://github.com/Raphaelf98/contactformer) were evaluated 
in three different experiments, a grasp and shake, pick and drop and table clear experiment. The toolsuite features inference scripts along with launch files to retrive success rates for each of models and experiments.
# install 
```
git clone https://github.com/Raphaelf98/masters_thesis_sim_experiments
```
# environment
Copy *.g file to ../robotic/rai-robotModels/scenarios  