import matplotlib.pyplot as plt
from cv_vla.curriculum.scheduler import CurriculumScheduler
import numpy as np
scheduler = CurriculumScheduler(total_epochs=args.total_epochs)

for epoch in [0,10,20,30,40,50]:

    progress = scheduler.progress(epoch)

    timesteps = np.arange(5,51)

    x = np.linspace(0,1,len(timesteps))

    early_bias = np.exp(-5*x)

    uniform = np.ones(len(timesteps))

    weights = (1-progress)*early_bias + progress*uniform
    weights /= weights.sum()

    plt.figure()
    plt.plot(timesteps, weights)
    plt.title(f"Epoch {epoch}")
    plt.xlabel("Perturbation timestep")
    plt.ylabel("Probability")
    plt.show()