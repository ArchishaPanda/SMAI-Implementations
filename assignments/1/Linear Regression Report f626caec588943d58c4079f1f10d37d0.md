# Linear Regression Report

# Linear Regression

## Simple Regression

Visualization of Train, Test and Val Split of Regression Dataset

![regression_data_split.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/regression_data_split.png)

### Degree 1 Fitting

$$
y=b_0+b_1x
$$

```python
For Train Set
MSE:0.3736248020441241
Standard Deviation:0.6112485599525974
Variance:0.3736247915669485
For Test Set
MSE:0.2547211913555295
Standard Deviation:0.5046991097233375
Variance:0.25329067109435227
For Val Set
MSE:0.2702814558531246
Standard Deviation:0.5198860027478376
Variance:0.24662696400179224
```

![lin_reg_result.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/lin_reg_result.png)

### Experimenting With Learning Rates

```python
			Learning Rate, MSE, Standard Deviation, Varaince
Train	1e-06,1.8486488255632725,1.3596502585456571,1.2500982672076684
Test	1e-06,1.3295162793460054,1.1530465208941074,0.8470981959843062
Val		1e-06,1.245917269600652,1.1162066428760635,0.8348806087229242
Train	0.0001,1.564061573305364,1.2506244733353669,1.1528405068436758
Test	0.0001,1.0837473929308925,1.0410318885273844,0.7601584133477898
Val		0.0001,1.0200922706797229,1.009996173596575,0.7625316261158572
Train	0.01,**0.3736248020441241**,0.6112485599525974,0.3736247915669485
Test	0.01,**0.2547211913555295**,0.5046991097233375,0.25329067109435227
Val   0.01,**0.2702814558531246**,0.5198860027478376,0.24662696400179224
Train	0.1,0.37362317896448816,0.6112472322755238,0.3736231789640875
Test	0.1,0.25525198312548963,0.5052246857839486,0.25381722629770687
Val		0.1,0.2704978757677125,0.5200941028003611,0.24680320554448265
Train	1,2.5153306770484268e+22,158597940624.9787,1.623586056909792e+20
Test	1,2.5679354017958804e+22,160247789432.36255,1.825035796788742e+20
Val		1,2.503231273227047e+22,158216031843.3959,1.3333534180293276e+20
```

From above data, it can be seen that model performs best for learning rate **0.01**.

### Degree > 1

### Comparing With Different Learning Rates and k

Given the data, the best learning rate and k combination is **0.01** and **21**.

![poly_reg_result.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/poly_reg_result.png)

```python
  		Degree,Learning Rate, MSE, Standard Deviation, Variance
Train 21,0.01,0.020381203448210976,0.14276275231379848,0.020357753690851136
Test  21,0.01,0.010948071033896637,0.10463303031976393,0.010504445581171366
Val   21,0.01,0.01603041675852949,0.12661128211391548,0.015510431843222571
```

### Parameters of Best Model

```python
k: 21
Learning Rate: 0.01
Coefficients: [ 0.49996866  1.00792893  0.90220559  0.66515019  0.69068787  0.47229698
  0.50420579  0.35015198  0.36309359  0.26961701  0.25702165  0.21614995
  0.17576727  0.18143438  0.11176582  0.16034958  0.05961761  0.1496133
  0.01543162  0.14708853 -0.02366152  0.15139597]
```

### Initialization Matters

If we start with a completely opposite curve, convergence takes longer than if we start with a curve somewhat shaped like our train dataset. This can be demonstrated by comparing the MSE after a certain number of epochs in the good and bad initialization.

$$
y = x^5
-5x^4-10x^3+4x^2+3x-2
$$

![iteration_0060.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/iteration_0060.png)

$$
y=x^5
$$

![iteration_0060.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/iteration_0060%201.png)

For the bad initialization, MSE is 8 after 60 epochs while for the good initialization it is less than 0.6 after 60 epochs. This clearly shows that the good initialization is closer to convergence.

## Regularization

### Visualizing Training Dataset

![regularisation_data_split.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/regularisation_data_split.png)

### Without Regularization

![all_degrees_plot.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/all_degrees_plot.png)

![overfit_demo.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/overfit_demo.png)

### With L1 Regularization

![all_degrees_plot.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/all_degrees_plot%201.png)

![overfit_demo.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/overfit_demo%201.png)

### With L2 Regularization

![all_degrees_plot.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/all_degrees_plot%202.png)

![overfit_demo.png](Linear%20Regression%20Report%20f626caec588943d58c4079f1f10d37d0/overfit_demo%202.png)

From the MSE versus Degree Curve, we can see that L1 regularization does a better job for this dataset to reduce overfitting. However both the regularization techniques clearly do reduce overfitting in above case.