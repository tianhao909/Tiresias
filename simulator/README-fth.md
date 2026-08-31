GPU cluster simulator in Tiresias
===
1. What's included in this folder ?
    1. ``run_sim.py``: The main function script of this simulator
    2. ``flags.py``: Input parser ``class _FlagValues``
    3. ``cluster.py``: GPU cluster ``class _Cluster``; there are multiple switches under the cluster. The infrastructure hierarchy looks like `cluster->switch->node`.
    4. ``switch.py``: Network switch ``class _Switch`` under the cluster. Each switch includes all the server nodes connected under it. From the resource perspective, a switch means a group of nodes. 
    5. ``node.py``: GPU server node ``class _Node`` with resources including CPU, memory, and GPUs
    5. ``jobs.py``: define ``class _TFJobs`` as the collection of DL jobs, and the subclass ``class g_job`` for individual DL job with GPU
    5. ``models.py``: Model information. Based on the given model, get the memory usage (CPU, GPU) and tensor-size (in MB) distribution of the model (10 CNN models from Tensorflow-benchmark)
    6. ``log.py``: Log function for the simulator
    7. ``util.py``: Utility funcitons
    7. ``*_job.csv``: Job trace file, with the following necessary fields: ``job_id,num_gpu,submit_time,iterations,model_name,duration,interval``
    8. ``nxxgxx.csv`` and ``cluster_spec.csv``:  Cluster spec file, including the fields: ``num_switch,num_node_p_switch,num_gpu_p_node,num_cpu_p_node,mem_p_node``
    9. ``yarn-gputxxxx.csv``: The GPU-time distribution of jobs from YARN. The jobs are sampled for every ``xxxx``seconds (1000, 5000, 10000). This is needed for ``Gittins Index`` policy.


2. Before the exection, what's needed?
    1. Infrastructure details
    Define the hierarchy and resource capacity of the infrastructure in ``cluster_spec.csv``. For example, we have a cluster with 4 racks (switches). Under each rack (switch), there are 32 nodes. And each node has 128 CPU cores, 256 GB memory, and 8 GPUs. Then ``cluster_spec.csv`` will look like this:
        ```csv
        num_switch,num_node_p_switch,num_gpu_p_node,num_cpu_p_node,mem_p_node
        4,32,8,128,256
        ```
    2. Job trace
    The job trace to simulate. For each job, the simulator needs the following information:
       * ``job_id``: for tracking
       * ``num_gpu``: gpu requirement
       * ``submit_time``: when the job is submitted. The simulator is event-based and discrete-time. Therefore, the time value starts from ``0``, and in second-scale.
       * ``iterations``: the number of iterations to training. For the scheduling schemes in Tiresias, they are not relying on this information.
       * ``model_name``: what's the model in that job. This is used to estimate the CPU and GPU memory usage, and tensor size (in MB, only consider the large tensors).
       * ``duration``: how long this job will run. This information is used to generate job completion event by the simulator.
       * ``interval``: job submission interval from this job to the next job
    

3. How to run the simulator?
    A simple example of the execution commend should be: (**``python2.7``** is required)
    ```bash
    python2.7 run_sim.py --cluster_spec=n32g4.csv --print --scheme=yarn --trace_file=480_job.csv --schedule=dlas --log_path=test_1
    ```
    The following options are necessary:
    * ``--cluster_spec``: infrastructure spec file
    * ``--trace_file``: job trace
    * ``--scheme``: **placement scheme**
    * ``--schedule``: **scheduler**

    Optional inputs:
    * ``--print``: print debug information
    * ``--log_path``: the output path of the log (cluster, job). The default will be ``time-stamp`` folder under current path

4. What are the placement and scheduling algorithms provided?
    *Placement*: This simulator can't simulate the performance impact from different placement schemes. The job placement only affect resource allocation and job queuing delay.
    * ``count``: just resource counting
    * ``yarn``: get GPUs from the same server nodes under the same switch
    * ``random``: randomly select GPUs from the entire cluster

    *Scheduling*
    * ``fifo``
    * ``fjf``: Fit-job-first. Jobs are scheduled in FIFO order in a best-effort manner. It allows job jumping when following jobs can fit into the available resource (the current job needs more)
    * ``sjf``: Smallest-job-first, in terms of GPU requirement
    * ``lpjf``: longest pending job first
    * ``shorest``: shorestest remaining time job first
    * ``shorest-gpu``: shortest-remaining-gputime job first
    * ``dlas``: discretized LAS (just time-based)
        In ``jobs.py``,  you need to specify ``num_queue`` and ``queue_limit`` for ``MLFQ`` (also for ``dlas-gpu``, and ``gittins``)
        ```python
        # Example1: there are two queues, and the threshold for Q1 is 3600 seconds
        self.num_queue = 2
        self.queue_limit = [3600]

        # Example2: there are four queues, and the threshold for queues is 3600, 7200, 18000 seconds
        self.num_queue = 2
        self.queue_limit = [3600, 7200, 18000]
        ```
    * ``dlas-gpu``: discretized LAS (gpu-time-based)
    * ``gittins``: discretized Gittins Index (gpu-time-based)


5. What's the output?
    Based on the ``--log_path``, all the output files are in that folder (e.g., ``result-20190210-12-20-37`` including:
    1. ``cluster.csv``: cluster-level resource utilization info at each event point
    2. ``jobs.csv``: the job execution information
    3. ``cpu.csv``, ``gpu.csv``, ``memory.csv``, ``network.csv``: those are the utilization details of each resource unit at event points. However, those logs are not accurate under some combinations of placement and scheduler. When ``count`` is chosen, those files are not generated.

    The output logs are defined in ``log.py``; You can modify that file to adjust the output information.


Others
--------------
The code of this part is not polished yet and may be hard to read. For questions, please contact [Juncheng Gu](http://web.eecs.umich.edu/~jcgu/) (jcgu@umich.edu).



以下是 Tiresias GPU 集群模拟器文档的逐行中文翻译：

### Tiresias 中的 GPU 集群模拟器
===

#### 1. 此文件夹中包含什么？
1.  **`run_sim.py`**: 该模拟器的主函数脚本。
2.  **`flags.py`**: 输入解析器类 `_FlagValues`。
3.  **`cluster.py`**: GPU 集群类 `_Cluster`；集群下有多个交换机。基础设施层级为 `集群 -> 交换机 -> 节点`。
4.  **`switch.py`**: 集群下的网络交换机类 `_Switch`。每个交换机包含与其连接的所有服务器节点。从资源角度看，一个交换机代表一组节点。
5.  **`node.py`**: GPU 服务器节点类 `_Node`，包含 CPU、内存和 GPU 等资源。
6.  **`jobs.py`**: 定义了深度学习作业集合类 `_TFJobs`，以及针对单个带 GPU 的深度学习作业的子类 `g_job`。
7.  **`models.py`**: 模型信息。基于给定模型，获取该模型的内存占用（CPU、GPU）和张量大小（以 MB 为单位）的分布（来自 Tensorflow-benchmark 的 10 个 CNN 模型）。
8.  **`log.py`**: 模拟器的日志功能。
9.  **`util.py`**: 工具函数。
10. **`*_job.csv`**: 作业追踪（Trace）文件，包含以下必要字段：`job_id`（作业ID）、`num_gpu`（GPU数量）、`submit_time`（提交时间）、`iterations`（迭代次数）、`model_name`（模型名称）、`duration`（持续时间）、`interval`（间隔时间）。
11. **`nxxgxx.csv` 和 `cluster_spec.csv`**: 集群规格文件，包含以下字段：`num_switch`（交换机数量）、`num_node_p_switch`（每个交换机的节点数）、`num_gpu_p_node`（每个节点的 GPU 数）、`num_cpu_p_node`（每个节点的 CPU 数）、`mem_p_node`（每个节点的内存量）。
12. **`yarn-gputxxxx.csv`**: 来自 YARN 的作业 GPU 时间分布。作业每隔 `xxxx` 秒（1000, 5000, 10000）采样一次。这是 `Gittins Index`（吉廷斯索引）策略所必需的。

---

#### 2. 执行前需要准备什么？
1.  **基础设施详情**
    在 `cluster_spec.csv` 中定义基础设施的层级和资源容量。例如，我们有一个包含 4 个机架（交换机）的集群。每个机架下有 32 个节点。每个节点有 128 个 CPU 核心、256 GB 内存和 8 个 GPU。那么 `cluster_spec.csv` 如下所示：
    ```csv
    num_switch,num_node_p_switch,num_gpu_p_node,num_cpu_p_node,mem_p_node
    4,32,8,128,256
    ```
2.  **作业追踪（Job Trace）**
    要模拟的作业追踪文件。对于每个作业，模拟器需要以下信息：
    *   `job_id`: 用于追踪作业。
    *   `num_gpu`: GPU 需求量。
    *   `submit_time`: 作业提交的时间。模拟器是基于事件和离散时间的。因此，时间值从 `0` 开始，单位为秒。
    *   `iterations`: 训练的迭代次数。对于 Tiresias 中的调度方案，它们不依赖此信息。
    *   `model_name`: 作业中使用的模型。这用于估计 CPU 和 GPU 内存占用以及张量大小（以 MB 为单位，仅考虑大张量）。
    *   `duration`: 该作业将运行多长时间。此信息被模拟器用于生成作业完成事件。
    *   `interval`: 当前作业与下一个作业之间的提交间隔。

---

#### 3. 如何运行模拟器？
执行命令的一个简单示例如下：（需要 **`python2.7`**）
```bash
python2.7 run_sim.py --cluster_spec=n32g4.csv --print --scheme=yarn --trace_file=480_job.csv --schedule=dlas --log_path=test_1
```
以下选项是必需的：
*   `--cluster_spec`: 基础设施规格文件。
*   `--trace_file`: 作业追踪文件。
*   `--scheme`: **放置策略（Placement scheme）**。
*   `--schedule`: **调度器（Scheduler）**。

可选输入：
*   `--print`: 打印调试信息。
*   `--log_path`: 日志输出路径（集群、作业）。默认将在当前路径下创建以“时间戳”命名的文件夹。

---

#### 4. 提供了哪些放置和调度算法？
**放置策略（Placement）**：此模拟器无法模拟不同放置方案带来的性能影响。作业放置仅影响资源分配和作业排队延迟。
*   `count`: 仅进行资源计数。
*   `yarn`: 从同一交换机下的相同服务器节点获取 GPU。
*   `random`: 在整个集群中随机选择 GPU。

**调度策略（Scheduling）**
*   `fifo`: 先来先服务。
*   `fjf`: 适合作业优先（Fit-job-first）。作业按 FIFO 顺序调度，但采用尽力而为模式。当后续作业可以放入可用资源时，允许跳过当前无法满足需求的作业。
*   `sjf`: 最短作业优先（根据 GPU 需求量）。
*   `lpjf`: 最长挂起作业优先。
*   `shortest`: 最短剩余时间作业优先。
*   `shortest-gpu`: 最短剩余 GPU 时间作业优先。
*   `dlas`: 离散 LAS（仅基于时间）。
    在 `jobs.py` 中，你需要为 `MLFQ`（也适用于 `dlas-gpu` 和 `gittins`）指定 `num_queue`（队列数量）和 `queue_limit`（队列阈值）：
    ```python
    # 示例1：有两个队列，Q1 的阈值为 3600 秒
    self.num_queue = 2
    self.queue_limit = [3600]

    # 示例2：有四个队列，队列阈值分别为 3600, 7200, 18000 秒
    self.num_queue = 4
    self.queue_limit = [3600, 7200, 18000]
    ```
*   `dlas-gpu`: 离散 LAS（基于 GPU 时间）。
*   `gittins`: 离散吉廷斯索引（基于 GPU 时间）。

---

#### 5. 输出结果是什么？
根据 `--log_path` 的设置，所有输出文件都位于该文件夹中（例如 `result-20190210-12-20-37`），包括：
1.  **`cluster.csv`**: 每个事件点的集群级资源利用率信息。
2.  **`jobs.csv`**: 作业执行信息。
3.  **`cpu.csv`, `gpu.csv`, `memory.csv`, `network.csv`**: 这些是每个资源单元在事件点的利用率详情。然而，在某些放置和调度组合下，这些日志可能不准确。当选择 `count` 时，不会生成这些文件。

输出日志在 `log.py` 中定义；你可以修改该文件以调整输出信息。

---

#### 其他
这部分代码尚未经过润色，可能较难阅读。如有疑问，请联系 [Juncheng Gu](http://web.eecs.umich.edu/~jcgu/) (jcgu@umich.edu)。