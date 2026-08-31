# Prediction-powered inference for time series across space

This repository contains the code for the experiments in "Prediction-powered inference for time series across space."

There are two experiments. The first is the data-splitting experiment, which is discussed in Section 4.1 and Appendix G. The second is the weather experiment, which is discussed in Section 5.1 and Appendix I. 

The experiments require Python as well as the `sklearn`, `numpy`, and `scipy` packages.

## Data-splitting experiment
To run the experiment, run the following command.

```
python data-splitting.py
```

The output from running the experiment is stored in `output/data-splitting/`. The code for processing the output from the experiment into the Monte Carlo averages and standard errors reported in Tables 1 and 3 is in `results.ipynb`.

## Weather experiments.

### Less extreme weather
To run the experiment, run the following command.

```
python -u less-extreme-weather.py > output/less-extreme-weather/out.log 2>&1
```

The output from running the experiment is stored in `output/less-extreme-weather/`. The code for processing the output from the experiment into the Monte Carlo averages and standard errors reported in Tables 2 and 4 is in `results.ipynb`.

### More extreme weather
To run the experiment, run the following command.

```
python -u more-extreme-weather.py > output/more-extreme-weather/out.log 2>&1
```

The output from running the experiment is stored in `output/less-extreme-weather/`. The code for processing the output from the experiment into the Monte Carlo averages and standard errors reported in Tables 2 and 4 is in `results.ipynb`.



