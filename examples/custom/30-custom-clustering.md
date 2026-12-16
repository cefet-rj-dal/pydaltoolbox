# Custom Clustering

A custom clusterer implements `fit` (storing the training data so the evaluation metrics can
use it) and `cluster` (returning labels). Here the custom clusterer wraps scikit-learn's BIRCH
backend under the DAL `Clusterer` contract.

## A custom clusterer subclassing `Clusterer`


```python
from sklearn.cluster import Birch

import pydaltoolbox as dal


class ClusterBirchCustom(dal.Clusterer):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def fit(self, data, **kwargs):
        data = self._prepare_fit(data)  # stores train_data for the evaluation metrics
        self.model = Birch(n_clusters=self.k).fit(data.to_numpy(float))
        return self

    def cluster(self, data, **kwargs):
        return self.model.predict(self._features(data))
```

## Same clustering workflow


```python
iris = dal.datasets.iris()
x = iris.drop(columns="Species")
ref = iris["Species"]

model = ClusterBirchCustom(k=3).fit(x)
clu = model.cluster(x)
model.evaluate(clu, ref)["metrics"]
```

    C:\Python\Lib\site-packages\joblib\externals\loky\backend\context.py:131: UserWarning: Could not find the number of physical cores for the following reason:
    [WinError 2] O sistema não pode encontrar o arquivo especificado
    Returning the number of logical cores instead. You can silence this warning by setting LOKY_MAX_CPU_COUNT to the number of cores you want to use.
      warnings.warn(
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
    




        metric      value      goal      type
    0     wcss  94.141592  minimize  internal
    1  entropy   0.515579  minimize  external



## What to observe
- `fit` calls `self._prepare_fit(data)` so the internal metrics can see the training data.
- `cluster` returns labels; everything else (evaluation) is inherited.

## References
- Zhang, T., Ramakrishnan, R., and Livny, M. (1996). *BIRCH: An Efficient Data Clustering
  Method for Very Large Databases.*
