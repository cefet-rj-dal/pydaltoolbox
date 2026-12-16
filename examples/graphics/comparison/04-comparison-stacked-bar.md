# Stacked Bar Chart (plot_stackedbar)

## About the chart
- Stacked bars: shows each category's composition by summing groups; useful for cumulative proportions.

## Environment setup


```python
import pydaltoolbox as dal

iris = dal.datasets.iris()
```

## Aggregate two metrics by species


```python
agg = iris.groupby("Species", as_index=False)[["sepal_length", "sepal_width"]].mean()
agg
```




          Species  sepal_length  sepal_width
    0      setosa         5.006        3.428
    1  versicolor         5.936        2.770
    2   virginica         6.588        2.974



## Build a stacked bar chart


```python
ax = dal.plot_stackedbar(agg)
ax.figure
```




    
![png](fig/04-comparison-stacked-bar/output_5_0.png)
    




    
![png](fig/04-comparison-stacked-bar/output_5_1.png)
    


## References
- Wickham, H. (2016). *ggplot2: Elegant Graphics for Data Analysis.* Springer.
- Cleveland, W. S. (1994). *The Elements of Graphing Data* (2nd ed.). Hobart Press.
