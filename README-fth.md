Tiresias -- A GPU Cluster Manager for Distributed Deep Learning Training without complete job information
====

Tiresias is a GPU cluster resource manager that aims at minimizing distributed deep learning (DDL) jobs’ completion times with partial or no a priori knowledge. It does not rely on any intermediate DL algorithm states (e.g., training loss values) or framework specifics (e.g., tensors-to-parameter server mapping).

DDL training jobs bring some unique challenges to the cluster manager:
1. unpredictable training time 
2. over-aggressive job consolidation 
3. all-or-nothing resource allocation
4. inflexibility in GPU sharing (job preemption and resumption)

Tiresias tackles those challenges with the **Discretized-2DAS** (two-dimensional age/attained-service based) scheduler and the model profile-based job placement scheme.
The *2DAS* scheduler, which considers both the spatial (GPU requirements) and temporal (job's executed time) aspects of DDL jobs, has two scheduling algorithms (*Discretized 2D-LAS* and *Discretized 2D-Gittins Index*). They can minimize the average JCT with no and partial job knowledge, respectively. 
The profile-based job placement scheme can appropriately relax the consolidation constraints and maintain the resource (GPU) utilization of cluster without hurting jobs’ performance.

Out testbed experiments and large-scale trace-driven simulations show 
that Tiresias improves the average JCT by up to 5.5x (2x) over current production solutions (state-of-the-art DDL cluster scheduler), 
and it performs comparably to the solution using perfect knowledge of all job characteristics.

Detailed design and performance are available in our [NSDI'19 paper](https://www.usenix.org/conference/nsdi19/presentation/gu).


What's in this repository?
-----------

1. Discrete-time simulator of GPU cluster manager for DL training jobs (with both the job scheduler and placement scheme)

**Coming soon ...**  

2. Network(RDMA)-level message profiler for DL models

3. ...

Others
-----------
1. What's **LAS** (Least-Attained Service) algorithm?  
    Nuyens, Misja, and Adam Wierman. "The foreground–background queue: a survey." Performance evaluation 65.3-4 (2008): 286-307.

2. What's **Gittins Index** policy?  
    Gittins, John, Kevin Glazebrook, and Richard Weber. Multi-armed bandit allocation indices. John Wiley & Sons, 2011.





**Tiresias —— 一种在作业信息不完整情况下的分布式深度学习训练 GPU 集群管理器**

Tiresias 是一个 GPU 集群资源管理器，旨在部分或完全没有先验知识的情况下，最小化分布式深度学习（DDL）作业的完成时间（JCT）。它不依赖于任何中间深度学习算法状态（例如训练损失值）或特定框架细节（例如张量到参数服务器的映射）。

分布式深度学习（DDL）训练作业给集群管理器带来了一些独特的挑战：

*   不可预测的训练时间
*   过度激进的作业合并（consolidation）
*   “全有或全无”的资源分配
*   GPU 共享的不灵活性（作业抢占与恢复）

Tiresias 通过离散化的 2DAS（基于二维时长/已获服务的）调度器和基于模型剖析（profile）的作业放置方案来解决这些挑战。2DAS 调度器同时考虑了 DDL 作业的空间（GPU 需求）和时间（作业已执行时间）维度，包含两种调度算法（离散化 2D-LAS 和离散化 2D-Gittins Index）。它们可以分别在没有作业知识和具有部分作业知识的情况下，最小化平均作业完成时间（JCT）。基于剖析的作业放置方案可以适当放宽整合约束，并在不损害作业性能的情况下维持集群的资源（GPU）利用率。

我们的测试台实验和大规模追踪驱动（trace-driven）模拟表明，Tiresias 相比当前的生产解决方案（以及最先进的 DDL 集群调度器），将平均 JCT 提高了多达 5.5 倍（或 2 倍），且其性能与使用完美作业特征知识的解决方案相当。

详细的设计和性能数据可在我们的 NSDI'19 论文中找到。

**此仓库中包含什么？**

*   深度学习训练作业 GPU 集群管理器的离散时间模拟器（包含作业调度器和放置方案）
*   即将推出...
*   针对深度学习模型的网络（RDMA）级消息剖析器
*   ...
*   其他

**什么是 LAS（最小已获服务，Least-Attained Service）算法？**
Nuyens, Misja, and Adam Wierman. "The foreground–background queue: a survey." Performance evaluation 65.3-4 (2008): 286-307.

**什么是 Gittins 指数（Gittins Index）策略？**
Gittins, John, Kevin Glazebrook, and Richard Weber. Multi-armed bandit allocation indices. John Wiley & Sons, 2011.