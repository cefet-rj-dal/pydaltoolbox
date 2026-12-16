# Smoothing by Clustering (SmoothingCluster)

## About the technique
- `SmoothingCluster`: discretization/smoothing by class-aware clustering, so the grouping is influenced by the target class.

## Didactic goal
Discretization turns a continuous variable into a small set of ordered bins; smoothing reduces noise by summarizing values into those bins. Choosing the number of bins is the key decision.

## Environment setup


```python
import warnings

import pandas as pd

import pydaltoolbox as dal

warnings.filterwarnings("ignore")
```

## Apply the discretization and inspect the bins


```python
iris = dal.datasets.iris()
sm = dal.SmoothingCluster("Species", n=3).fit(iris[["sepal_length", "Species"]])
bins = sm.transform(iris["sepal_length"])
pd.Series(bins).value_counts().sort_index()
```

      File "C:\Python\Lib\site-packages\joblib\externals\loky\backend\context.py", line 247, in _count_physical_cores
        cpu_count_physical = _count_physical_cores_win32()
      File "C:\Python\Lib\site-packages\joblib\externals\loky\backend\context.py", line 299, in _count_physical_cores_win32
        cpu_info = subprocess.run(
            "wmic CPU Get NumberOfCores /Format:csv".split(),
            capture_output=True,
            text=True,
        )
      File "C:\Python\Lib\subprocess.py", line 554, in run
        with Popen(*popenargs, **kwargs) as process:
             ~~~~~^^^^^^^^^^^^^^^^^^^^^^
      File "C:\Python\Lib\subprocess.py", line 1038, in __init__
        self._execute_child(args, executable, preexec_fn, close_fds,
        ~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                            pass_fds, cwd, env,
                            ^^^^^^^^^^^^^^^^^^^
        ...<5 lines>...
                            gid, gids, uid, umask,
                            ^^^^^^^^^^^^^^^^^^^^^^
                            start_new_session, process_group)
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      File "C:\Python\Lib\subprocess.py", line 1552, in _execute_child
        hp, ht, pid, tid = _winapi.CreateProcess(executable, args,
                           ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
                                 # no special security
                                 ^^^^^^^^^^^^^^^^^^^^^
        ...<4 lines>...
                                 cwd,
                                 ^^^^
                                 startupinfo)
                                 ^^^^^^^^^^^^
    




    4.953846    52
    5.817021    47
    6.774510    51
    Name: count, dtype: int64



## Optimize the number of bins and refit


```python
tuned = dal.SmoothingCluster("Species", n=range(1, 9)).fit(iris[["sepal_length", "Species"]])
tuned.n
```




    8



## References
- Han, J., Kamber, M., and Pei, J. (2011). *Data Mining: Concepts and Techniques.* (Discretization)
