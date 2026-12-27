"""DSRL at flow step k for GR00T N1.5 on RoboCasa365 (exp35): PyTorch port of the adsrl_pi0 recipe.

env.py      RoboCasa envs in worker processes that run whole action chunks and stop at success
policy.py   GR00T's 4-step flow sampler with the agent's noise injected at step k, and the agent's features
agent.py    SAC over the noise (DSRL-pi0's learner, in PyTorch, on GR00T's frozen features)
"""
