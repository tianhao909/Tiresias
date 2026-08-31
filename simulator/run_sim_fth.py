from __future__ import print_function  # 兼容Python 2和3的print函数
import csv  # 用于读取CSV格式文件
import re  # 正则表达式模块，用于字符串匹配
import sys  # 系统相关功能，如获取最大整数sys.maxint
import types  # 类型判断相关（此处未使用）
import time  # 时间处理
import math  # 数学运算
# parse args
import argparse  # 命令行参数解析（此处未直接使用，因为用了自定义flags）
import copy  # 深拷贝/浅拷贝
import os  # 操作系统接口

import util  # 自定义工具函数模块
import flags  # 自定义命令行参数解析模块（类似Google的gflags）
import jobs  # 作业管理模块
import cluster  # 集群资源管理模块
import log  # 日志记录模块
import lp  # 线性规划或放置策略模块

# 导入但被注释掉的模块（未使用）
# import hosts
# import placement_scheme as scheme
# import cmd

# 定义命令行参数：trace_file（作业跟踪文件路径）
flags.DEFINE_string('trace_file', 'tf_job.csv',
                '''提供TF作业跟踪文件（*.csv, *.txt）。
                    *.csv文件使用','作为分隔符；*.txt文件使用' '作为分隔符。
                    默认文件是tf_job.csv''')

# 定义日志输出路径，默认为当前时间戳命名的文件夹
flags.DEFINE_string('log_path', 'result-' + time.strftime("%Y%m%d-%H-%M-%S", time.localtime()),
                '''仿真输出文件夹，包含集群/节点/GPU使用轨迹、等待队列信息。
                默认文件夹是 result-[当前时间]''')

# 定义作业放置策略（placement scheme）
flags.DEFINE_string('scheme', 'yarn',
                '''
                作业放置策略：
                0.count：仅统计资源，不分配具体GPU/CPU
                1.yarn：模拟MS YARN的放置方式
                2.random：随机放置
                3.crandom：先集中再随机（consolidate + random）
                4.greedy：贪心放置
                5.balance：负载均衡放置
                6.cbalance：集中+均衡
                默认是 yarn''')

# 定义作业调度策略（schedule policy）
flags.DEFINE_string('schedule', 'fifo',
                '''
                作业调度策略：
                1.fifo：先进先出
                2.fjf：按FIFO顺序，优先运行能放下的作业（fit job first）
                3.sjf：最短作业优先（按GPU数量？）
                4.lpjf：最长等待作业优先
                5.shortest：剩余时间最短优先
                6.shortest-gpu：剩余GPU时间最短优先
                7.dlas：离散化LAS（Least Attained Service）
                8.dlas-gpu：基于GPU时间的DLAS
                默认是 fifo''')

# 注释掉的旧scheme定义（保留但不用）
# flags.DEFINE_string('scheme', 'random',
#                 ''' TF作业放置策略（PS和worker）。
#                     策略：
#                         1.random：随机将PS和worker放在所有主机上
#                         2.none：所有作业使用相同放置（如ps0都在Node1）
#                         3.half_random：每个作业仍每机一个PS/worker，但位置随机
#                     默认是 random ''')

# 集群拓扑参数：交换机数量
flags.DEFINE_integer('num_switch', 1, 
                '''集群规格的一部分：集群中交换机的数量，默认是1''')

# 每个交换机下的节点数
flags.DEFINE_integer('num_node_p_switch', 32, 
                '''集群规格的一部分：每个交换机下连接的节点数，默认是32''')

# 每个节点的GPU数量
flags.DEFINE_integer('num_gpu_p_node', 8, 
                '''集群规格的一部分：每个节点上的GPU数量，默认是8''')

# 每个节点的CPU数量
flags.DEFINE_integer('num_cpu_p_node', 64,
                '''集群规格的一部分：每个节点上的CPU数量，默认是64''')

# 每个节点的内存容量（GB）
flags.DEFINE_integer('mem_p_node', 256,
                '''集群规格的一部分：每个节点的内存容量，默认是128（但这里设为256）''')

# 从文件读取集群规格（会覆盖上面的参数）
flags.DEFINE_string('cluster_spec', None,
                '''集群规格文件路径，该文件会覆盖num_switch等参数。
                文件格式：
                    num_switch,num_node_p_switch,num_gpu_p_node
                    int,int,int''')

# 是否打印详细信息
flags.DEFINE_boolean('print', False, 
                '''是否启用信息打印输出，默认是False''')

# 是否立即刷新标准输出（避免缓冲导致看不到实时输出）
flags.DEFINE_boolean('flush_stdout', True, 
                '''是否刷新stdout，默认是True''')

# 版本号
flags.DEFINE_version('0.1')

# 解析命令行参数并存储到FLAGS对象中
FLAGS = flags.FLAGS

# 准备全局作业列表（JOBS是一个jobs.JOBS类的实例）
JOBS = jobs.JOBS

# 获取集群对象（CLUSTER是一个cluster.CLUSTER类的实例）
CLUSTER = cluster.CLUSTER

# 获取日志对象（LOG是一个log.LOG类的实例）
LOG = log.LOG


def parse_job_file(trace_file):
    # 打开作业跟踪文件
    fd = open(trace_file, 'r')
    deli = ','  # 默认分隔符是逗号
    if ((trace_file.find('.csv') == (len(trace_file) - 4))):  # 如果是.csv文件
        deli = ','
    elif ((trace_file.find('.txt') == (len(trace_file) - 4))):  # 如果是.txt文件
        deli = ' '

    # 使用csv.DictReader读取文件，每行转为字典，键为列名
    reader = csv.DictReader(fd, delimiter = deli) 
    ''' 从作业跟踪文件中添加作业 '''
    keys = reader.fieldnames  # 获取所有字段名（列头）
    util.print_fn('--------------------------------- 从文件 %s 读取TF作业 ---------------------------------' % trace_file) 
    util.print_fn('    我们得到以下字段:\n        %s' % keys)
    job_idx = 0  # 作业索引计数器
    for row in reader:  # 遍历每一行（每个作业）
        # 将当前行（作业信息）添加到JOBS中
        JOBS.add_job(row)
        # JOBS.read_job_info(job_idx, 'num_gpu')  # （注释掉的调试代码）
        job_idx += 1

    # 断言：确保添加的作业数等于JOBS内部记录的作业数
    assert job_idx == len(JOBS.job_list) 
    assert JOBS.num_job == len(JOBS.job_list) 
    # JOBS.print_all_job_size_info()  # （注释掉的调试代码）
    JOBS.sort_all_jobs()  # 对所有作业按提交时间排序
    # print(lp.prepare_job_info(JOBS.job_list[0]))  # （注释掉的调试代码）
    util.print_fn('---------------------------------- 总共获取 %d 个TF作业 ----------------------------------' % job_idx)
    # JOBS.read_all_jobs()  # （注释掉的调试代码）
    fd.close()  # 关闭文件


def parse_cluster_spec():
    # 如果指定了集群规格文件
    if FLAGS.cluster_spec:
        print(FLAGS.cluster_spec)  # 打印文件路径
        spec_file = FLAGS.cluster_spec
        fd = open(spec_file, 'r')
        deli = ','
        if ((spec_file.find('.csv') == (len(spec_file) - 4))):
            deli = ','
        elif ((spec_file.find('.txt') == (len(spec_file) - 4))):
            deli = ' '
        # 读取规格文件（应只有一行）
        reader = csv.DictReader(fd, delimiter = deli) 
        keys = reader.fieldnames
        util.print_fn(keys)  # 打印字段名
        # 检查必要字段是否存在
        if 'num_switch' not in keys:
            return
        if 'num_node_p_switch' not in keys:
            return
        if 'num_gpu_p_node' not in keys:
            return
        if 'num_cpu_p_node' not in keys:
            return
        if 'mem_p_node' not in keys:
            return
        
        ''' 文件应该只有一行数据 '''
        assert reader.line_num == 1  # 实际上line_num在读取前是0，这里逻辑可能有误，但假设��有一行

        ''' 读取集群规格并更新FLAGS '''
        for row in reader:
            FLAGS.num_switch = int(row['num_switch'])
            FLAGS.num_node_p_switch = int(row['num_node_p_switch'])
            FLAGS.num_gpu_p_node = int(row['num_gpu_p_node'])
            FLAGS.num_cpu_p_node = int(row['num_cpu_p_node'])
            FLAGS.mem_p_node = int(row['mem_p_node'])
        fd.close()

    # 打印最终的集群规格
    util.print_fn("num_switch: %d" % FLAGS.num_switch)
    util.print_fn("num_node_p_switch: %d" % FLAGS.num_node_p_switch)
    util.print_fn("num_gpu_p_node: %d" % FLAGS.num_gpu_p_node)
    util.print_fn("num_cpu_p_node: %d" % FLAGS.num_cpu_p_node)
    util.print_fn("mem_p_node: %d" % FLAGS.mem_p_node)

    ''' 初始化集群基础设施（根据上述参数创建节点、GPU等）'''
    CLUSTER.init_infra()
    # util.print_fn(lp.prepare_cluster_info())  # （注释掉的调试代码）
    util.print_fn('--------------------------------- 集群规格解析结束 ---------------------------------')
    return 


'''
尝试为作业分配资源（GPU、CPU、内存等）
'''
def try_get_job_res(job):
    '''
    根据FLAGS.scheme选择不同的放置策略
    '''
    if FLAGS.scheme == 'yarn':
        ret = CLUSTER.ms_yarn_placement(job)  # 使用YARN风格的放置
    elif FLAGS.scheme == 'balance':
        ret = lp.placement(job)  # 使用负载均衡放置（可能调用线性规划）
        # ret = lp.min_new_job(job)  # （注释掉的替代方案）
    elif FLAGS.scheme == 'random':
        ret = CLUSTER.random_placement(job)  # 随机放置
    elif FLAGS.scheme == 'crandom':
        ret = CLUSTER.consolidate_random_placement(job)  # 先集中再随机
    elif FLAGS.scheme == 'greedy':
        ret = CLUSTER.greedy_placement(job)  # 贪心放置（尽量填满节点）
    elif FLAGS.scheme == 'gandiva':
        ret = CLUSTER.gandiva_placement(job)  # Gandiva论文中的放置策略
    elif FLAGS.scheme == 'count':
        ret = CLUSTER.none_placement(job)  # 仅检查资源是否足够，不实际分配
    else:
        ret = CLUSTER.ms_yarn_placement(job)  # 默认使用YARN
    if ret == True:
        # job['status'] = 'RUNNING'  # （状态在调用方设置）
        pass
    return ret  # 返回是否成功分配资源


'''
Gandiva调度器仿真（假设作业可切片执行）
''' 
def gandiva_sim_jobs(gputime=False, solve_starvation=0):
    '''
    新作业加入结束队列末尾，但任何能放下的作业都按FIFO顺序执行
    '''
    cur_time = JOBS.job_events[0]['time']  # 当前仿真时间初始化为第一个事件时间
    node_release = False  # 标记是否有节点资源被释放
    time_diff = 0  # 上次到本次的时间差
    while (len(JOBS.job_events) + len(JOBS.pending_jobs) + len(JOBS.running_jobs))> 0:  # 只要还有事件或作业就继续
        # 调整Gandiva的节点集合（可能涉及迁移）
        CLUSTER.gandiva_node_set_adjust(cur_time, JOBS, LOG)
        print("%d-%d, %d, %d " % (cur_time, len(JOBS.job_events), len(JOBS.pending_jobs), len(JOBS.running_jobs)))
        # 更新正在运行作业的进度（时间切片执行）
        node_release = CLUSTER.time_slicing_execute(cur_time, JOBS, LOG, time_diff)

        # 检查当前时间是否有新作业到达
        event = util.search_dict_list(JOBS.job_events, 'time', cur_time)
        if event != None:
            # 对于每个新到达的作业，尝试分配资源
            for s_job in event['start_jobs']:
                ret = try_get_job_res(s_job)
                if ret == False:  # 分配失败，加入等待队列
                    JOBS.move_to_pending(s_job)
                else:  # 分配成功，标记开始时间并加入运行队列
                    s_job['start_time'] = cur_time
                    JOBS.running_jobs.append(s_job)
                    util.print_fn('----作业[%d] 开始运行' % s_job['job_idx'])

            # 移除已处理的事件
            JOBS.job_events.remove(event)

        # 如果有节点资源被释放，尝试启动等待队列中的作业
        if node_release: 
            for p_job in JOBS.pending_jobs:
                ret = try_get_job_res(p_job)
                if ret == True:
                    JOBS.remove_from_pending(p_job, cur_time)  # 从等待队列移除
                    p_job['start_time'] = cur_time
                    JOBS.running_jobs.append(p_job)
                    util.print_fn('----作业[%d] 从等待队列开始运行' % p_job['job_idx'])

        node_release = False  # 重置标志

        # 如果没有更多事件，时间步进10单位
        if len(JOBS.job_events) <= 0:
            cur_time = cur_time + 10
            time_diff = 10
        else:
            # 否则找到下一个最早事件的时间
            JOBS.job_events.sort(key = lambda e:e.__getitem__('time'))
            next_e_time = JOBS.job_events[0]['time']

            # 如果10单位后超过下一个事件时间，则只前进到那个时间点
            if (cur_time + 10) > next_e_time:
                time_diff = int(next_e_time - cur_time)
                cur_time = next_e_time
            else:
                cur_time = cur_time + 10
                time_diff = 10

        # cur_time = cur_time + 1  # （注释掉的简单步进）


def one_queue_fifo_sim_jobs():
    '''
    FIFO调度：作业按到达顺序运行；新作业加到等待队列末尾
    '''
    while (len(JOBS.job_events) + len(JOBS.pending_jobs))> 0:  # 只要还有事件或等待作业
        if len(JOBS.job_events) == 0:
            util.print_fn("集群规模不足以运行该作业")
            break

        event = JOBS.job_events[0]  # 取第一个事件
        event_time = event['time']
        # util.print_fn('--------------------------------- 处理事件[时间 %d]------------------------------------' % event_time)
        # 处理结束的作业：释放资源并记录完成
        has_ejob = False
        for e_job in event['end_jobs']:
            CLUSTER.release_job_res(e_job)  # 释放该作业占用的资源
            LOG.job_complete(e_job, event_time)  # 记录作业完成日志
            has_ejob = True

        # 处理新到达的作业：全部加入等待队列
        for s_job in event['start_jobs']:
            JOBS.move_to_pending(s_job)

        # 如果有空闲GPU，尝试启动等待队列中的作业（按FIFO顺序）
        if CLUSTER.check_free_gpu() > 0:
            new_start_list = list()  # 临时存储本次能启动的作业
            for p_job in JOBS.pending_jobs:
                ret = try_get_job_res(p_job)
                if ret == True:
                    new_start_list.append(p_job)  # 先记录，避免在遍历时修改列表
                else:
                    break  # FIFO要求连续，一旦不能放就停止（因为后面作业更大？）
            # 实际移除并设置结束事件
            for ns_job in new_start_list:
                JOBS.remove_from_pending(ns_job, event_time)
                JOBS.add_job_end_event(ns_job)  # 添加作业结束事件
                util.print_fn('----作业[%d] 从等待队列开始运行' % ns_job['job_idx'])

        # 移除已处理的事件，并对剩余事件按时间排序
        JOBS.job_events.pop(0)
        JOBS.job_events.sort(key = lambda e:e.__getitem__('time'))

        LOG.checkpoint(event_time)  # 记录当前时间点的集群状态快照


def fit_first_sim_jobs():
    '''
    Fit-First调度：新作业加入等待队列末尾，但只要能放下就立即运行（不严格FIFO，但按等待顺序扫描）
    '''
    while (len(JOBS.job_events) + len(JOBS.pending_jobs))> 0:
        if len(JOBS.job_events) == 0:
            util.print_fn("集群规模不足以运行该作业")
            break

        event = JOBS.job_events[0]
        event_time = event['time']
        # 处理结束作业
        for e_job in event['end_jobs']:
            CLUSTER.release_job_res(e_job)
            LOG.job_complete(e_job, event_time)

        # 新作业加入等待队列
        for s_job in event['start_jobs']:
            JOBS.move_to_pending(s_job)

        new_start_list = list()
        for p_job in JOBS.pending_jobs:
            if CLUSTER.check_free_gpu() <= 0:  # 没有空闲GPU就停止
                break
            ret = try_get_job_res(p_job)
            if ret == True:
                new_start_list.append(p_job)
            else:
                continue  # 继续尝试下一个（不像FIFO那样break）

        for ns_job in new_start_list:
            JOBS.remove_from_pending(ns_job, event_time)
            JOBS.add_job_end_event(ns_job)
            util.print_fn('----作业[%d] 从等待队列开始运行' % ns_job['job_idx'])

        # 移除事件并排序
        JOBS.job_events.pop(0)
        JOBS.job_events.sort(key = lambda e:e.__getitem__('time'))

        LOG.checkpoint(event_time)


def smallest_first_sim_jobs(gputime=False):
    '''
    最短作业优先调度：新作业加入可运行队列，队列按GPU数量（或剩余时间）排序，优先运行小作业
    '''
    end_events = list()  # 动态生成的作业结束事件列表
    while (len(JOBS.job_events) + len(JOBS.runnable_jobs))> 0:
        if (len(JOBS.job_events) + len(end_events)) == 0:
            util.print_fn("集群规模不足以运行该作业")
            break

        # 决定下一个事件是作业到达还是作业结束
        start_time = sys.maxint  # 初始化为极大值
        if len(JOBS.job_events) > 0:
            start_event = JOBS.job_events[0]
            start_time = start_event['time']
        end_time = sys.maxint
        if len(end_events) > 0:
            end_event = end_events[0]
            end_time = end_event['time']

        # 选择时间更早的事件
        if end_time < start_time:
            event_time = end_time
            event = end_events[0]
        elif end_time > start_time:        
            event_time = start_time
            event = JOBS.job_events.pop(0)  # 弹出开始事件
        elif end_time == start_time and end_time != sys.maxint:
            # 同一时间既有开始又有结束，合并处理
            event_time = start_time
            event = JOBS.job_events.pop(0)
            event['end_jobs'] = end_events[0]['end_jobs']

        assert event_time == event['time']  # 确保时间一致

        # 处理结束的作业
        if 'end_jobs' in event:
            for e_job in event['end_jobs']:
                CLUSTER.release_job_res(e_job)
                LOG.job_complete(e_job, event_time)
                JOBS.runnable_jobs.remove(e_job)  # 从可运行队列移除

        # 处理新到达的作业
        if 'start_jobs' in event:
            for s_job in event['start_jobs']:
                JOBS.move_to_runnable(s_job)  # 加入可运行队列（初始状态为PENDING）
                s_job['remaining_time'] = s_job['duration']  # 剩余时间初始化为总时长
                s_job['remaining_gputime'] = int(s_job['remaining_time'] * s_job['num_gpu'])  # 剩余GPU时间
                util.print_fn('---- 作业[%d] 已添加' % s_job['job_idx'])

        # 更新所有可运行作业的状态（运行中或等待中）
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                tmp = int(event_time - rjob['last_check_time'])  # 计算自上次检查以来经过的时间
                rjob['total_executed_time'] = int(rjob['total_executed_time'] + tmp)
                rjob['last_check_time'] = event_time
                rjob['remaining_time'] = int(rjob['duration'] - rjob['total_executed_time'])
                if gputime:
                    rjob['remaining_gputime'] = int(rjob['remaining_time'] * rjob['num_gpu'])
            elif 'PENDING' == rjob['status']:
                tmp = int(event_time - rjob['last_check_time']) 
                rjob['pending_time'] = int(rjob['pending_time'] + tmp)
                rjob['last_check_time'] = event_time
            elif 'END' == rjob['status']:  # 几乎不可能发生
                JOBS.runnable_jobs.remove(rjob)
                pass

        # 按GPU数量排序（从小到大），实现“最短”优先（这里用GPU数代表作业大小）
        JOBS.runnable_jobs.sort(key = lambda e:e.__getitem__('num_gpu'))
        run_jobs = list()      # 本次将运行的作业
        preempt_jobs = list()  # 本次将被抢占的作业
        # 清空集群当前分配（为重新调度做准备）
        CLUSTER.empty_infra()
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                if 'placements' in rjob: 
                    del rjob['placements'][:]  # 清除之前的放置信息
            ret = try_get_job_res(rjob)  # 尝试为作业分配资源
            if True == ret:
                if sys.maxint == rjob['start_time']:  # 如果是第一次运行
                    rjob['start_time'] = event_time
                if rjob['status'] == 'PENDING':
                    run_jobs.append(rjob)  # 记录从等待转为运行的作业
            else:
                if rjob['status'] == 'RUNNING':
                    preempt_jobs.append(rjob)  # 记录需要被抢占的作业
                continue

        # 更新作业状态：被抢占的设为PENDING，新运行的设为RUNNING
        for job in preempt_jobs:
            job['status'] = 'PENDING'
            job['preempt'] = int(job['preempt'] + 1)  # 抢占次数加1
        for job in run_jobs:
            job['status'] = 'RUNNING'
            job['resume'] = int(job['resume'] + 1)  # 恢复次数加1

        # 重新计算所有运行中作业的结束时间，并生成新的结束事件
        del end_events[:]  # 清空之前的结束事件
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                end_time = int(event_time + rjob['remaining_time'])  # 结束时间 = 当前时间 + 剩余时间
                tmp_dict = util.search_dict_list(end_events, 'time', end_time)  # 查找是否已有该时间点的事件
                if tmp_dict == None:
                    # 没有则新建
                    tmp_dict = dict()
                    tmp_dict['time'] = end_time
                    tmp_dict['end_jobs'] = list()
                    tmp_dict['end_jobs'].append(rjob)
                    end_events.append(tmp_dict)
                else:
                    # 有则追加
                    tmp_dict['end_jobs'].append(rjob)
        end_events.sort(key = lambda e:e.__getitem__('time'))  # 按时间排序

        LOG


def cal_shortest_expected_remaining(job_data, a):
    # 从 job_data 字典中取出 'data' 键对应的列表，该列表包含作业持续时间的样本数据
    data = job_data['data']
    # 找到第一个大于 a 的元素在 data 列表中的索引 idx（使用生成器表达式和 next 函数）
    idx = next(x[0] for x in enumerate(data) if x[1] > a)

    # 如果 idx 是最后一个有效索引（即 job_data['num'] - 1），说明 a 已经超过倒数第二个样本值
    if idx == (job_data['num'] - 1):
        # 直接返回最后一个样本值作为剩余期望时间
        return data[idx]

    # 计算从 idx 到倒数第二个元素（不包括最后一个）之间的元素个数
    num = job_data['num'] - 1 - idx 
    # 计算这些元素的平均值，并保留两位小数后返回
    return round(sum(data[idx: (job_data['num'] - 1)]) * 1.0 / num, 2)


def shortest_first_sim_jobs(gputime=False):
    '''
    新作业被添加到待处理队列末尾，
    但在调度时，优先运行（GPU）执行时间最短的作业，直到资源不足为止。
    '''
    # 初始化一个空列表，用于记录作业结束事件
    end_events = list()
    # 当还有未处理的作业事件或可运行作业时，继续模拟
    while (len(JOBS.job_events) + len(JOBS.runnable_jobs)) > 0:
        # 如果既没有新作业到达事件也没有结束事件，则说明集群资源不足以运行任何作业
        if (len(JOBS.job_events) + len(end_events)) == 0:
            util.print_fn("该集群资源不足以运行作业")
            break

        # 确定下一个事件是“作业到达”还是“作业结束”
        start_time = sys.maxsize  # 初始化为最大整数值（代表无穷大）
        if len(JOBS.job_events) > 0:
            start_event = JOBS.job_events[0]  # 获取最早到达的作业事件
            start_time = start_event['time']  # 提取其发生时间
        end_time = sys.maxsize
        if len(end_events) > 0:
            end_event = end_events[0]  # 获取最早结束的作业事件
            end_time = end_event['time']  # 提取其发生时间

        # 比较两个事件的时间，选择更早发生的作为当前事件
        if end_time < start_time:
            event_time = end_time
            event = end_events[0]
        elif end_time > start_time:        
            event_time = start_time
            # 弹出并处理最早到达的作业事件
            event = JOBS.job_events.pop(0)
        elif end_time == start_time and end_time != sys.maxsize:
            # 如果同时发生，则优先处理到达事件，并合并结束事件信息
            event_time = start_time
            event = JOBS.job_events.pop(0)
            event['end_jobs'] = end_events[0]['end_jobs']

        # 断言确保事件时间一致
        assert event_time == event['time']

        # 处理结束的作业：释放资源、记录日志、从可运行列表中移除
        if 'end_jobs' in event:
            for e_job in event['end_jobs']:
                # 释放该作业占用的集群资源（如 GPU）
                CLUSTER.release_job_res(e_job)
                # 记录作业完成日志
                LOG.job_complete(e_job, event_time)
                # 从可运行作业列表中移除已完成的作业
                JOBS.runnable_jobs.remove(e_job)

        # 处理新到达的作业：加入可运行队列，并初始化相关属性
        if 'start_jobs' in event:
            for s_job in event['start_jobs']:
                # 将新作业移动到可运行状态（初始为 PENDING）
                JOBS.move_to_runnable(s_job)
                # 如果调度策略是 'shortest-expected'，则计算其剩余期望时间
                if FLAGS.schedule == 'shortest-expected':
                    s_job['remaining_expected'] = cal_shortest_expected_remaining(JOBS.job_dist_data, 0)
                # 初始化剩余实际执行时间为总持续时间
                s_job['remaining_time'] = s_job['duration']
                # 如果按 GPU 时间调度，则计算剩余 GPU 时间（= 剩余时间 × GPU 数量）
                s_job['remaining_gputime'] = int(s_job['remaining_time'] * s_job['num_gpu'])
                util.print_fn('---- 作业[%d] 已添加' % s_job['job_idx'])

        # 更新所有可运行作业的状态（根据当前事件时间）
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                # 计算自上次检查以来经过的时间
                tmp = int(event_time - rjob['last_check_time']) 
                # 累加已执行总时间
                rjob['total_executed_time'] = int(rjob['total_executed_time'] + tmp)
                # 更新上次检查时间
                rjob['last_check_time'] = event_time
                # 更新剩余实际执行时间
                rjob['remaining_time'] = int(rjob['duration'] - rjob['total_executed_time'])
                # 如果是 'shortest-expected' 策略，重新计算剩余期望时间（基于已执行时间）
                if FLAGS.schedule == 'shortest-expected':
                    # 注意：这里原代码写的是 s_job，应为 rjob（可能是笔误）
                    rjob['remaining_expected'] = cal_shortest_expected_remaining(JOBS.job_dist_data, rjob['total_executed_time'])
                if gputime:
                    # 更新剩余 GPU 时间
                    rjob['remaining_gputime'] = int(rjob['remaining_time'] * rjob['num_gpu'])
            elif 'PENDING' == rjob['status']:
                # 对于等待中的作业，累加等待时间
                tmp = int(event_time - rjob['last_check_time']) 
                rjob['pending_time'] = int(rjob['pending_time'] + tmp)
                rjob['last_check_time'] = event_time
            elif 'END' == rjob['status']: # 几乎不可能发生
                JOBS.runnable_jobs.remove(rjob)
                pass

        # 根据调度策略对可运行作业排序：最短期望时间 / 最短 GPU 时间 / 最短实际时间
        if FLAGS.schedule == 'shortest-expected':
            JOBS.runnable_jobs.sort(key = lambda e:e.__getitem__('remaining_expected'))
        else:
            if gputime:
                JOBS.runnable_jobs.sort(key = lambda e:e.__getitem__('remaining_gputime'))
            else:
                JOBS.runnable_jobs.sort(key = lambda e:e.__getitem__('remaining_time'))

        # 准备运行和抢占的作业列表
        run_jobs = list()
        preempt_jobs = list()
        # 清空集群当前分配的资源（为新一轮调度做准备）
        CLUSTER.empty_infra()
        # 遍历排序后的可运行作业，尝试分配资源
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                # 如果作业正在运行但 placements 存在，则清空（重置放置信息）
                if 'placements' in rjob: 
                    del rjob['placements'][:]
            # 尝试为作业分配所需资源（如 GPU）
            ret = try_get_job_res(rjob) 
            if True == ret:
                # 分配成功
                if sys.maxsize == rjob['start_time']:
                    # 如果是首次运行，设置开始时间为当前事件时间
                    rjob['start_time'] = event_time
                if rjob['status'] == 'PENDING':
                    # 如果之前是等待状态，现在要运行，加入 run_jobs 列表
                    run_jobs.append(rjob)
            else:
                # 分配失败
                if rjob['status'] == 'RUNNING':
                    # 如果原本在运行，现在无法继续，需被抢占
                    preempt_jobs.append(rjob)
                continue

        # 更新被抢占作业的状态为 PENDING，并增加抢占次数
        for job in preempt_jobs:
            job['status'] = 'PENDING'
            job['preempt'] = int(job['preempt'] + 1)
        # 更新新运行作业的状态为 RUNNING，并增加恢复次数
        for job in run_jobs:
            job['status'] = 'RUNNING'
            job['resume'] = int(job['resume'] + 1)

        # 重新构建结束事件列表：为每个正在运行的作业计算其预计结束时间
        del end_events[:]  # 清空旧的结束事件
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                end_time = int(event_time + rjob['remaining_time'])
                # 在 end_events 中查找是否已有相同结束时间的事件
                tmp_dict = util.search_dict_list(end_events, 'time', end_time)
                if tmp_dict == None:
                    # 若无，则新建一个结束事件字典
                    tmp_dict = dict()
                    tmp_dict['time'] = end_time
                    tmp_dict['end_jobs'] = list()
                    tmp_dict['end_jobs'].append(rjob)
                    end_events.append(tmp_dict)
                else:
                    # 若有，则将当前作业加入该事件的结束作业列表
                    tmp_dict['end_jobs'].append(rjob)
        # 按结束时间对结束事件排序
        end_events.sort(key = lambda e:e.__getitem__('time'))

        # 记录当前时间点的系统状态（用于日志或分析）
        LOG.checkpoint(event_time)



def multi_dlas_sim_jobs(gputime=False, solve_starvation=0):
    '''
    1. 不同 GPU 数量的作业应有不同的 DLAS 阈值；
    2. 每类作业的资源分配模式应动态确定。

    TODO: 每类作业应有独立的 DLAS 调度队列；
    '''
    # 初始化结束事件列表
    end_events = list()
    # 下一次作业队列跳转（如降级或提升）的时间，初始设为无穷大
    next_job_jump = sys.maxsize
    # 资源预留更新间隔（秒）
    reserve_interval = 600
    # 下一次预留更新时间
    next_reserve = reserve_interval
    # 主循环：只要还有作业事件或任何 GPU 类别的可运行作业，就继续
    while (len(JOBS.job_events) + int(sum(len(k.runnable_jobs) for k in JOBS.gpu_job.values()))) > 0:
        if (len(JOBS.job_events) + len(end_events)) == 0:
            util.print_fn("该集群资源不足以运行作业")
            break

        # 确定下一个事件时间（作业到达或结束）
        start_event = None
        start_time = sys.maxsize
        if len(JOBS.job_events) > 0:
            start_event = JOBS.job_events[0]
            start_time = start_event['time']
        end_event = None
        end_time = sys.maxsize
        if len(end_events) > 0:
            end_event = end_events[0]
            end_time = end_event['time']
        
        event_time = sys.maxsize
        event = dict()
        event['time'] = sys.maxsize
        if end_time < start_time:
            event_time = end_time
            event = end_event
        elif end_time > start_time:        
            event_time = start_time
            event = start_event
        elif end_time == start_time and end_time != sys.maxsize:
            event_time = start_time
            event = start_event
            event['end_jobs'] = end_events[0]['end_jobs']

        assert event_time == event['time']

        # 如果下一次队列跳转时间比当前事件更早，则优先处理跳转
        if event_time > next_job_jump:
            event_time = next_job_jump
            event = dict()

        # 如果到了资源预留更新时间，则处理预留
        if event_time > next_reserve:
            event_time = copy.copy(next_reserve)
            event = dict()
            next_reserve += reserve_interval
            JOBS.reserve_gpus(CLUSTER.num_gpu)

        # 处理结束的作业
        if 'end_jobs' in event:
            for e_job in event['end_jobs']:
                # 调用统一的作业结束处理函数（释放资源、更新队列等）
                JOBS.end_job(e_job)
                LOG.job_complete(e_job, event_time)
                util.print_fn('---- 作业[%d] %dG 已完成' % (e_job['job_idx'], e_job['num_gpu']))

        # 处理新到达的作业
        if 'start_jobs' in event:
            for s_job in event['start_jobs']:
                # 移动到可运行状态（内部会按 GPU 数量分类）
                JOBS.move_to_runnable(s_job)
                s_job['q_id'] = 0  # 新作业默认进入第 0 队列
                # 将作业加入对应 GPU 数量类别下的第 0 队列
                JOBS.gpu_job[s_job['num_gpu']].queues[0].append(s_job)
                util.print_fn('---- 作业[%d] 已添加' % s_job['job_idx'])
            # 弹出已处理的到达事件
            JOBS.job_events.pop(0)

        # 重置结束事件和跳转时间
        del end_events[:]
        min_end_time = sys.maxsize
        tmp_end_event = dict()
        next_job_jump = sys.maxsize

        # 遍历每种 GPU 数量的作业类别
        for num_gpu, gjob in JOBS.gpu_job.items(): 
            if len(gjob.runnable_jobs) <= 0:
                continue
            print('~~~~~ 正在处理 %d-GPU 的 %d 个作业 ~~~~~' % (num_gpu, len(gjob.runnable_jobs)), end=' ')

            # 更新每个可运行作业的状态
            for rjob in gjob.runnable_jobs:
                if 'RUNNING' == rjob['status']:
                    tmp = int(event_time - rjob['last_check_time']) 
                    rjob['total_executed_time'] = int(rjob['total_executed_time'] + tmp)
                    rjob['executed_time'] = int(rjob['executed_time'] + tmp)  # 用于决定队列优先级
                    rjob['last_check_time'] = event_time

                    # 检查是否需要降级（demotion）到更低优先级队列
                    j_gt = 0
                    if gputime:
                        j_gt = int(rjob['executed_time'] * rjob['num_gpu'])  # GPU 时间
                    else:
                        j_gt = int(rjob['executed_time'])  # 实际时间
                    cur_qid = rjob['q_id']
                    # 如果不在最后一级队列，且已执行时间超过当前队列阈值，则降级
                    if cur_qid < int(gjob.num_queue - 1):
                        if j_gt >= gjob.queue_limit[cur_qid]:
                            rjob['q_id'] = int(cur_qid + 1)
                            gjob.queues[rjob['q_id']].append(rjob)
                            gjob.queues[cur_qid].remove(rjob)
                            print("作业 %d 降级到 Q%d" % (rjob['job_idx'], rjob['q_id']))

                elif 'PENDING' == rjob['status']:
                    tmp = int(event_time - rjob['last_check_time']) 
                    rjob['last_check_time'] = event_time
                    rjob['pending_time'] = int(rjob['pending_time'] + tmp)
                    if rjob['executed_time'] > 0:
                        rjob['last_pending_time'] = int(rjob['last_pending_time'] + tmp)
                    # 防饥饿机制：如果等待时间过长，提升回高优先级队列
                    if solve_starvation > 0 and rjob['q_id'] > 0 and rjob['total_executed_time'] > 0 and rjob['executed_time'] > 0:
                        if rjob['last_pending_time'] >= int(rjob['executed_time'] * solve_starvation):
                            rjob['executed_time'] = 0
                            rjob['last_pending_time'] = 0
                            gjob.queues[0].append(rjob)
                            gjob.queues[rjob['q_id']].remove(rjob)
                            rjob['q_id'] = 0
                            rjob['promote'] = int(rjob['promote'] + 1)

                elif 'END' == rjob['status']:
                    gjob.runnable_jobs.remove(rjob)
                    pass

            # 为当前 GPU 类别调度作业
            gjob.empty_gpu_alloc()  # 清空当前分配
            run_jobs = list()
            preempt_jobs = list()
            # 遍历所有队列（从高优先级到低优先级）
            for queue in gjob.queues:
                for job in queue:
                    # 如果有足够空闲 GPU
                    if gjob.alloc_free_gpus(job['num_gpu']):
                        if job['status'] == 'PENDING':
                            run_jobs.append(job)
                    else:
                        if job['status'] == 'RUNNING':
                            preempt_jobs.append(job)
                        continue
            
            util.print_fn('%d F' % gjob.free_gpu)

            # 更新作业状态
            for job in preempt_jobs:
                job['status'] = 'PENDING'
                job['preempt'] = int(job['preempt'] + 1)
            for job in run_jobs:
                job['status'] = 'RUNNING'
                job['resume'] = int(job['resume'] + 1)
                if job['start_time'] == sys.maxsize:
                    job['start_time'] = event_time

            # 将等待作业移到队列末尾（保持 FIFO）
            for queue in gjob.queues:
                pending_job = list()
                for job in queue: 
                    if job['status'] == 'PENDING':
                        pending_job.append(job)
                for job in pending_job: 
                    queue.remove(job)
                queue.extend(pending_job)

            # 构建结束事件（只记录最早结束时间）
            for rjob in gjob.runnable_jobs:
                if 'RUNNING' == rjob['status']:
                    remaining_time = rjob['duration'] - rjob['total_executed_time']
                    end_time = int(event_time + remaining_time)
                    if end_time < min_end_time:
                        tmp_end_event['time'] = end_time
                        tmp_end_event['end_jobs'] = list()
                        tmp_end_event['end_jobs'].append(rjob)
                        min_end_time = end_time
                    elif min_end_time == end_time:
                        tmp_end_event['end_jobs'].append(rjob)

            # 计算下一次可能的队列跳转时间（降级或提升）
            for rjob in gjob.runnable_jobs:
                if 'RUNNING' == rjob['status']:
                    qid = rjob['q_id']
                    if qid < int(gjob.num_queue - 1):
                        if gputime:
                            jump_time = int(math.ceil((gjob.queue_limit[qid] - rjob['executed_time'])/rjob['num_gpu']) + event_time)
                        else:
                            jump_time = int(gjob.queue_limit[qid] - rjob['executed_time'] + event_time)
                        if jump_time < next_job_jump:
                            next_job_jump = jump_time

                elif 'PENDING' == rjob['status']:
                    if solve_starvation > 0 and rjob['q_id'] > 0 and rjob['total_executed_time'] and rjob['executed_time'] > 0:
                        diff_time = int(rjob['executed_time'] * solve_starvation - rjob['last_pending_time'])
                        if diff_time > 0:
                            jump_time = int(diff_time + event_time)
                            if jump_time < next_job_jump:
                                next_job_jump = jump_time
                    
        # 如果有有效的结束事件，加入列表
        if min_end_time < sys.maxsize:
            end_events.append(tmp_end_event)

        # 记录多级 DLAS 调度的日志
        LOG.checkpoint_multi_dlas_gpu(event_time)    

    # 最终检查所有作业是否完成
    JOBS.completion_check()


def dlas_sim_jobs(gputime=False, solve_starvation=0): # 定义函数，gputime:是否按GPU时间计费，solve_starvation:解决饥饿的阈值参数
    '''
    作业执行时间 -- 优先级队列划分
    Q0:[0, 30min)
    Q1:[30min,1h)
    Q2:[1h, 2h)
    Q3:[2h, 00)

    在每个队列中，作业按“拟合优先”和“先进先出(FIFO)”原则调度
    如何避免饥饿？

    待办事项: 2. 添加 move_back (移回高优先级) 机制以避免饥饿
    '''
    import pdb; pdb.set_trace() # 导入调试工具并设置断点，程序运行到这里会暂停供检查
    end_events = list() # 创建一个空列表，用于存储作业结束事件
    next_job_jump = sys.maxint # 初始化下一次作业状态跳变时间为系统最大整数（sys.maxint 是 Python2 的最大整数常量）
    while (len(JOBS.job_events) + len(JOBS.runnable_jobs))> 0: # 只要还有待发生的事件或可运行的作业，就持续循环
        if (len(JOBS.job_events) + len(end_events)) == 0: # 如果既没有新作业要来，也没有作业要结束
            util.print_fn("This cluster is not large enough to run the job") # 调用工具函数打印：集群资源不足以运行该作业
            break # 跳出 while 循环

        # 决定下一个事件：是作业开始还是作业结束？
        start_event = None # 初始化开始事件变量为空
        start_time = sys.maxint # 初始化开始时间为无穷大
        if len(JOBS.job_events) > 0: # 如果作业事件列表中还有待处理事件
            start_event = JOBS.job_events[0] # 获取列表中的第一个事件（最先发生的）
            start_time = start_event['time'] # 获取该事件发生的时间点
        end_event = None # 初始化结束事件变量为空
        end_time = sys.maxint # 初始化结束时间为无穷大
        if len(end_events) > 0: # 如果结束事件列表中有作业即将运行完
            end_event = end_events[0] # 获取最先结束的事件
            end_time = end_event['time'] # 获取该结束时间点
        
        event_time = sys.maxint # 初始化当前处理的事件时间
        event = dict() # 创建一个空字典，用于存放当前事件的信息
        event['time'] = sys.maxint # 在字典中记录时间为无穷大
        if end_time < start_time: # 如果作业结束比新作业开始更早
            event_time = end_time # 将当前时间设为结束时间
            event = end_event # 当前事件设为结束事件
        elif end_time > start_time: # 如果新作业开始比作业结束更早       
            event_time = start_time # 将当前时间设为开始时间
            # event = JOBS.job_events.pop(0) # 注释掉的代码：本应弹出事件
            event = start_event # 当前事件设为开始事件
        elif end_time == start_time and end_time != sys.maxint: # 如果开始和结束时间相同且有效
            event_time = start_time # 时间设为开始时间
            # event = JOBS.job_events.pop(0) # 注释掉的代码
            event = start_event # 设定为开始事件
            event['end_jobs'] = end_events[0]['end_jobs'] # 合并事件：同时处理在该时间结束的作业

        assert event_time == event['time'] # 断言语句：确保时间计算逻辑没有错误，否则程序报错

        # 决定是作业自然(开始/结束)先发生，还是作业因时间片到期产生的“跳转”先发生
        if event_time > next_job_jump: # 如果跳转时间（如降级到下一级队列）比自然事件更早
            event_time = next_job_jump # 更新当前处理时间为跳转时间
            event = dict() # 重置事件对象，因为这是一个因时间推移触发的虚拟事件

        # 对于结束的作业，释放其占用的 GPU 资源
        if 'end_jobs' in event: # 如果事件字典中包含 'end_jobs' 键
            for e_job in event['end_jobs']: # 遍历所有在该时间点结束的作业
                CLUSTER.release_job_res(e_job) # 在集群对象中释放该作业占用的资源
                LOG.job_complete(e_job, event_time) # 记录日志：作业已完成
                # util.print_fn('---- job[%d] is completed' % e_job['job_idx']) # 打印作业完成信息
                JOBS.runnable_jobs.remove(e_job) # 从可运行作业列表中移除该作业
                JOBS.queues[e_job['q_id']].remove(e_job) # 从它所属的优先级队列中移除

        # 对于新到达的作业，加入可运行列表，初始状态为 Pending（挂起）
        if 'start_jobs' in event: # 如果事件字典中包含 'start_jobs' 键
            for s_job in event['start_jobs']: # 遍历所有新加入的作业
                JOBS.move_to_runnable(s_job) # 将作业移动到可运行状态
                s_job['q_id'] = 0 # 所有新作业初始分配到 Q0 优先级队列
                JOBS.queues[0].append(s_job) # 在 Q0 列表末尾添加该作业
                util.print_fn('---- job[%d] is added' % s_job['job_idx']) # 打印作业添加成功的消息
            # 弹出已处理的开始事件
            JOBS.job_events.pop(0) # 从列表中删除第一个元素，因为它已经处理过了

        # 更新所有作业的累计执行时间
        for rjob in JOBS.runnable_jobs: # 遍历当前所有可运行（包括运行中和等待中）的作业
            if 'RUNNING' == rjob['status']: # 如果作业状态是“正在运行”
                tmp = int(event_time - rjob['last_check_time']) # 计算从上次检查到现在经过的时间差
                rjob['total_executed_time'] = int(rjob['total_executed_time'] + tmp) # 累加总执行时间
                rjob['executed_time'] = int(rjob['executed_time'] + tmp) # 累加当前优先级周期内的执行时间
                rjob['last_check_time'] = event_time # 更新最后检查时间为当前时间

                # 检查作业是否需要降级到更低优先级的队列
                j_gt = 0 # 初始化计算用的执行时间变量
                if gputime: # 如果配置是按 GPU 时间（时间 * GPU个数）计算
                    j_gt = int(rjob['executed_time'] * rjob['num_gpu']) # 计算总 GPU 耗时
                else: # 否则按自然时间计算
                    j_gt = int(rjob['executed_time']) # 直接获取执行时间
                cur_qid = rjob['q_id'] # 获取当前所在的队列 ID
                if cur_qid < int(JOBS.num_queue - 1): # 如果当前不是最后一个（最低优先级）队列
                    if j_gt >= JOBS.queue_limit[cur_qid]: # 如果执行时间超过了当前队列的上限
                        rjob['q_id'] = int(cur_qid + 1) # 队列 ID 加 1，准备降级
                        JOBS.queues[rjob['q_id']].append(rjob) # 加入到下一级队列中
                        JOBS.queues[cur_qid].remove(rjob) # 从当前队列中移除
                        print("job %d demote to Q%d" % (rjob['job_idx'], rjob['q_id'])) # 打印降级信息

                if FLAGS.schedule == 'dlas-gpu-gittins': # 如果调度算法是 Gittins 指数策略
                    # rjob['rank'] = cal_r_gittins_index(JOBS.job_dist_data, j_gt) # 注释代码
                    rjob['rank'] = get_gittins_index(j_gt) # 计算作业的 Gittins 排��分

            elif 'PENDING' == rjob['status']: # 如果作业状态是“挂起等待”
                tmp = int(event_time - rjob['last_check_time']) # 计算等待了多久
                rjob['last_check_time'] = event_time # 更新最后检查时间
                rjob['pending_time'] = int(rjob['pending_time'] + tmp) # 累加总等待时间
                if rjob['executed_time'] > 0: # 如果作业曾经运行过（不是全新的作业）
                    rjob['last_pending_time'] = int(rjob['last_pending_time'] + tmp) # 累加自上次运行以来的等待时间
                # 如果开启了解决饥饿机制，且作业不在 Q0 且已运行过
                if solve_starvation > 0 and rjob['q_id'] > 0 and rjob['total_executed_time'] > 0 and rjob['executed_time'] > 0:
                    # 如果等待时间超过了已执行时间的指定倍数
                    if rjob['last_pending_time'] >= int(rjob['executed_time'] * solve_starvation):
                        rjob['executed_time'] = 0 # 重置执行时间计数（为了重新在 Q0 计算）
                        rjob['last_pending_time'] = 0 # 重置等待时间计数
                        JOBS.queues[0].append(rjob) # 提拔回 Q0 队列
                        JOBS.queues[rjob['q_id']].remove(rjob) # 从原队列移除
                        rjob['q_id'] = 0 # 设置队列 ID 为 0
                        rjob['promote'] = int(rjob['promote'] + 1) # 记录提拔（晋升）次数

                if FLAGS.schedule == 'dlas-gpu-gittins': # Gittins 策略下更新排名
                    if gputime: # 同上，按 GPU 时间计算
                        j_gt = int(rjob['executed_time'] * rjob['num_gpu'])
                    else: # 同上，按自然时间计算
                        j_gt = int(rjob['executed_time'])
                    # rjob['rank'] = cal_r_gittins_index(JOBS.job_dist_data, j_gt)
                    rjob['rank'] = get_gittins_index(j_gt) # 更新排名分数

            elif 'END' == rjob['status']: # 如果作业状态是结束（理论上这里不该发生，因为上面已处理）
                JOBS.runnable_jobs.remove(rjob) # 移除作业
                # util.print_fn('---- job[%d] completed' % rjob['job_idx'])
                pass # 不执行任何操作

        ''' 对每个队列中的作业进行调度决策 '''
        # 清空集群资源占用，准备重新分配
        CLUSTER.empty_infra() # 将集群资源计数器重置为初始状态
        # 用于存放本次决策需要运行和抢占的作业
        run_jobs = list() # 准备启动的作业列表
        preempt_jobs = list() # 准备被抢占（停止）的作业列表

        for queue in JOBS.queues: # 按照从 Q0 到 Q3 的顺序遍历优先级队列
            if FLAGS.schedule == 'dlas-gpu-gittins': # 如果是 Gittins 策略
                # 按照排名分和提交时间对队列内的作业进行降序排序
                queue.sort(key = lambda e:(e.__getitem__('rank'), e.__getitem__('r_submit_time')), reverse=True)
            for job in queue: # 遍历当前队列中的每一个作业
                if CLUSTER.free_gpu >= job['num_gpu']: # 如果集群剩余 GPU 足够运行该作业
                    # 应该运行
                    if job['status'] == 'PENDING': # 如果它之前是等待状态                   
                        run_jobs.append(job) # 将其加入待运行列表
                    CLUSTER.free_gpu = int(CLUSTER.free_gpu - job['num_gpu']) # 扣除对应的 GPU 数量
                else: # 如果 GPU 资源不够了
                    # 应该停止运行
                    if job['status'] == 'RUNNING': # 如果它之前正在运行                   
                        preempt_jobs.append(job) # 将其加入被抢占列表
                    continue # 继续检查队列中的下一个作业（可能更小的作业能挤进去）
        
        for job in preempt_jobs: # 遍历所有被抢占的作业
            job['status'] = 'PENDING' # 将状态改为“挂起”
            job['preempt'] = int(job['preempt'] + 1) # 记录抢占次数加 1
        for job in run_jobs: # 遍历所有新运行的作业
            job['status'] = 'RUNNING' # 将状态改为“运行中”
            job['resume'] = int(job['resume'] + 1) # 记录恢复运行次数加 1
            if job['start_time'] == sys.maxint: # 如果这是该作业第一次开始运行
                job['start_time'] = event_time # 记录作业的真正起始时间


        # 根据作业开始时间重新排序队列，确保公平性
        for queue in JOBS.queues: # 遍历每个队列
            pending_job = list() # 临时存放挂起的作业
            for job in queue: # 遍历队列中的作业
                if job['status'] == 'PENDING': # 如果是挂起状态
                    pending_job.append(job) # 存入临时列表
            for job in pending_job: # 从原队列中移除这些挂起的作业
                queue.remove(job) # 移除
            queue.extend(pending_job) # 再把它们按原顺序（FIFO）添加到队列末尾


        # 更新结束事件：重新计算所有运行中作业的预计结束时间，并找出最近的一个
        del end_events[:] # 清空当前的结束事件列表
        min_end_time = sys.maxint # 初始化最小结束时间为无穷大
        tmp_end_event = dict() # 临时存储最近的结束事件信息
        for rjob in JOBS.runnable_jobs: # 遍历所有可运行作业
            if 'RUNNING' == rjob['status']: # 只关心正在运行的
                remaining_time = rjob['duration'] - rjob['total_executed_time'] # 计算剩余所需时间
                end_time = int(event_time + remaining_time) # 计算预计结束的时间点
                if end_time < min_end_time: # 如果找到了一个更早结束的作业
                    tmp_end_event['time'] = end_time # 更新最小结束时间
                    tmp_end_event['end_jobs'] = list() # 初始化该时间点的结束作业列表
                    tmp_end_event['end_jobs'].append(rjob) # 加入该作业
                    min_end_time = end_time # 更新最小值
                elif min_end_time == end_time: # 如果有多个作业同时在这一刻结束
                    tmp_end_event['end_jobs'].append(rjob) # 都加入结束列表
        if min_end_time < sys.maxint: # 如果确实有作业在运行
            end_events.append(tmp_end_event) # 将这个最近的结束事件存入列表

        # 计算下一次“作业跳转”发生的最近时间（可能是降级或解决饥饿的晋升）
        next_job_jump = sys.maxint # 初始化
        for rjob in JOBS.runnable_jobs: # 遍历作业
            if 'RUNNING' == rjob['status']: # 如果作业正在运行，可能发生降级
                qid = rjob['q_id'] # 获取队列 ID
                if qid < int(JOBS.num_queue - 1): # 如果不是在最低优先级队列
                    if gputime: # 计算距离下一个队列限制还有多久（按 GPU 时间）
                        jump_time = int(math.ceil((JOBS.queue_limit[qid] - rjob['executed_time'])/rjob['num_gpu']) + event_time)
                    else: # 按自然时间计算
                        jump_time = int(JOBS.queue_limit[qid] - rjob['executed_time'] + event_time)
                    if jump_time < next_job_jump: # 记录全场最早的跳转时间
                        next_job_jump = jump_time

            elif 'PENDING' == rjob['status']: # 如果作业在等待，可能因为饥饿被晋升回 Q0
                if solve_starvation > 0 and rjob['q_id'] > 0 and rjob['total_executed_time'] and rjob['executed_time'] > 0:
                    # 计算还需要等待多久才能达到触发解决饥饿的阈值
                    diff_time = int(rjob['executed_time'] * solve_starvation - rjob['last_pending_time'])
                    if diff_time > 0: # 如果还需要时间
                        jump_time = int(diff_time + event_time) # 算出那个时间点
                        if jump_time < next_job_jump: # 记录最早的跳转时间
                            next_job_jump = jump_time
                    
        

        LOG.checkpoint(event_time) # 记录模拟器的检查点日志，保存当前时刻的状态



def get_gittins_index(a):
    # 获取作业分布数据
    job_info = JOBS.job_dist_data
    # 如果 a 超过倒数第二个样本值，Gittins 指数为 0（作业几乎完成）
    if a > job_info['data'][-2]:
        return 0
    # 找到第一个大于 a 的样本索引
    idx = next(x[0] for x in enumerate(job_info['data']) if x[1] > a)
    # 返回对应索引处预计算的 Gittins 指数
    return job_info['gittins'][idx]

def gittins_sim_jobs(job_dist_data, gputime=False, static_delta=True):
    '''
    吉廷斯指数（Gittins Index）调度算法模拟函数
    '''
    solve_starvation = 0  # 是否启用防饥饿机制（0表示不启用）
    end_events = list()  # 存储作业结束事件的列表
    next_job_jump = sys.maxsize  # 下一次队列跳转（如降级或升级）的时间点，初始化为最大整数
    next_gittins_unit = copy.copy(JOBS.gittins_delta)  # 下一次重新计算吉廷斯指数的时间单位（基于配置）

    # 主循环：只要还有待处理的作业事件或可运行作业，就继续模拟
    while (len(JOBS.job_events) + len(JOBS.runnable_jobs)) > 0:
        # 如果既没有新作业到达事件也没有作业结束事件，说明集群资源不足，无法运行任何作业
        if (len(JOBS.job_events) + len(end_events)) == 0:
            util.print_fn("该集群资源不足以运行作业")
            break

        # 确定下一个事件是“作业开始”还是“作业结束”
        start_event = None  # 初始化下一个开始事件为None
        start_time = sys.maxsize  # 初始化开始时间为最大整数（表示无穷大）
        if len(JOBS.job_events) > 0:  # 如果有作业到达事件
            start_event = JOBS.job_events[0]  # 取第一个（最早）的到达事件
            start_time = start_event['time']  # 获取其发生时间

        end_event = None  # 初始化下一个结束事件为None
        end_time = sys.maxsize  # 初始化结束时间为最大整数
        if len(end_events) > 0:  # 如果有作业结束事件
            end_event = end_events[0]  # 取第一个（最早）的结束事件
            end_time = end_event['time']  # 获取其发生时间

        # 初始化当前要处理的事件时间和事件字典
        event_time = sys.maxsize
        event = dict()
        event['time'] = sys.maxsize

        # 比较开始事件和结束事件的时间，选择更早发生的事件
        if end_time < start_time:
            event_time = end_time  # 结束事件更早
            event = end_event
        elif end_time > start_time:
            event_time = start_time  # 开始事件更早
            event = start_event
        elif end_time == start_time and end_time != sys.maxsize:  # 时间相同且有效
            event_time = start_time
            event = start_event
            # 如果同时有结束事件，合并结束作业列表到当前事件中
            event['end_jobs'] = end_events[0]['end_jobs']

        # 断言确保事件时间与事件字典中的时间一致（调试用）
        assert event_time == event['time']

        # 检查是否应该先处理吉廷斯指数更新事件（即是否到了next_gittins_unit时间）
        if event_time > next_gittins_unit:
            event_time = next_gittins_unit  # 将事件时间提前到吉廷斯更新时间
            event = dict()  # 创建一个空事件（仅用于触发指数更新）

        # 处理作业结束事件：释放资源、记录日志、从可运行列表中移除
        if 'end_jobs' in event:
            for e_job in event['end_jobs']:
                CLUSTER.release_job_res(e_job)  # 释放该作业占用的GPU等资源
                LOG.job_complete(e_job, event_time)  # 记录作业完成日志
                JOBS.runnable_jobs.remove(e_job)  # 从可运行作业列表中移除

        # 处理新到达的作业：将其加入可运行作业列表，并设为Q0队列（最高优先级）
        if 'start_jobs' in event:
            for s_job in event['start_jobs']:
                JOBS.move_to_runnable(s_job)  # 将作业状态设为可运行
                s_job['q_id'] = 0  # 所有新作业初始都在队列0（Q0）
                util.print_fn('---- 作业[%d] 已添加' % s_job['job_idx'])
            # 从事件队列中移除已处理的开始事件
            JOBS.job_events.pop(0)

        # 更新所有可运行作业的执行/等待时间
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:  # 如果作业正在运行
                tmp = int(event_time - rjob['last_check_time'])  # 计算自上次检查以来经过的时间
                rjob['total_executed_time'] += tmp  # 累加总执行时间
                rjob['executed_time'] += tmp  # 累加当前阶段执行时间（用于队列划分）
                rjob['last_check_time'] = event_time  # 更新最后检查时间

                # 根据gputime标志决定使用哪种时间度量（GPU-小时 or 墙钟时间）
                j_gt = int(rjob['executed_time'] * rjob['num_gpu']) if gputime else int(rjob['executed_time'])

                # 使用吉廷斯指数作为作业优先级（rank）
                rjob['rank'] = get_gittins_index(j_gt)  # 调用函数获取吉廷斯指数

            elif 'PENDING' == rjob['status']:  # 如果作业处于等待状态
                tmp = int(event_time - rjob['last_check_time'])  # 计算等待时间增量
                rjob['last_check_time'] = event_time  # 更新最后检查时间
                rjob['pending_time'] += tmp  # 累加总等待时间
                # 如果作业曾经运行过（executed_time > 0），则累加“上次运行后的等待时间”
                if rjob['executed_time'] > 0:
                    rjob['last_pending_time'] += tmp

                # 防饥饿机制（当前solve_starvation=0，此段不会执行）
                if solve_starvation > 0 and rjob['q_id'] > 0 and rjob['total_executed_time'] > 0 and rjob['executed_time'] > 0:
                    if rjob['last_pending_time'] >= int(rjob['executed_time'] * solve_starvation):
                        # 满足条件则提升回Q0队列
                        rjob['executed_time'] = 0
                        rjob['last_pending_time'] = 0
                        JOBS.queues[0].append(rjob)
                        JOBS.queues[rjob['q_id']].remove(rjob)
                        rjob['q_id'] = 0
                        rjob['promote'] += 1

                # 为等待作业也计算吉廷斯指数（基于已执行时间）
                j_gt = rjob['executed_time']
                rjob['rank'] = get_gittins_index(j_gt)

            elif 'END' == rjob['status']:  # 理论上不会发生，安全处理
                JOBS.runnable_jobs.remove(rjob)
                pass

        # 按吉廷斯指数（rank）对所有可运行作业排序（升序：指数越小越优先？注意：需确认get_gittins_index定义）
        JOBS.runnable_jobs.sort(key=lambda e: e.__getitem__('rank'))

        ''' 调度作业：按优先级顺序分配GPU资源 '''
        CLUSTER.empty_infra()  # 清空集群当前资源分配状态，准备重新调度
        run_jobs = list()  # 存放本轮将要运行的作业
        preempt_jobs = list()  # 存放本轮将被抢占（暂停）的作业

        # 遍历所有可运行作业（已按rank排序），尝试分配资源
        for job in JOBS.runnable_jobs:
            if CLUSTER.free_gpu >= job['num_gpu']:  # 如果剩余GPU足够
                if job['status'] == 'PENDING':  # 且作业当前在等待，则加入运行列表
                    run_jobs.append(job)
                CLUSTER.free_gpu -= job['num_gpu']  # 扣除已分配的GPU
            else:
                if job['status'] == 'RUNNING':  # 如果资源不足且作业正在运行，则需抢占
                    preempt_jobs.append(job)
                continue  # 资源不足且作业未运行，跳过

        # 执行抢占：将被抢占作业状态改为PENDING，并增加抢占计数
        for job in preempt_jobs:
            job['status'] = 'PENDING'
            job['preempt'] += 1

        # 执行运行：将新运行作业状态改为RUNNING，增加恢复计数，并记录开始时间（首次运行时）
        for job in run_jobs:
            job['status'] = 'RUNNING'
            job['resume'] += 1
            if job['start_time'] == sys.maxsize:  # 如果是第一次运行
                job['start_time'] = event_time  # 记录实际开始时间

        # 更新作业结束事件列表：找出所有运行中作业的最早结束时间
        del end_events[:]  # 清空旧的结束事件列表
        min_end_time = sys.maxsize  # 初始化最小结束时间为最大值
        tmp_end_event = dict()  # 临时存储具有相同最小结束时间的作业

        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                remaining_time = rjob['duration'] - rjob['total_executed_time']  # 剩余执行时间
                end_time = int(event_time + remaining_time)  # 预计结束时间
                if end_time < min_end_time:  # 找到更早的结束时间
                    tmp_end_event['time'] = end_time
                    tmp_end_event['end_jobs'] = [rjob]  # 重置作业列表
                    min_end_time = end_time
                elif min_end_time == end_time:  # 相同结束时间，追加作业
                    tmp_end_event['end_jobs'].append(rjob)

        # 如果找到了有效的结束时间，将其加入结束事件列表
        if min_end_time < sys.maxsize:
            end_events.append(tmp_end_event)

        # 更新下一次吉廷斯指数更新时间（此处逻辑可能有误，应为 += JOBS.gittins_delta 而非 += event_time）
        next_gittins_unit += event_time  # 注意：这会导致时间快速膨胀，可能是bug

        # 记录当前时间点的系统状态快照（用于日志或分析）
        LOG.checkpoint(event_time)


def dlas_pack_sim_jobs(gputime=False, solve_starvation=0):
    '''
    DLAS-PACK 调度算法模拟函数：
    作业按已执行时间划分为多个优先级队列（Q0, Q1, Q2...），
    Q0: [0, 30分钟), Q1: [30分钟, 1小时), Q2: [1小时, 2小时), Q3: [2小时, ∞)
    每个队列内部采用“适应优先 + FIFO”策略。
    solve_starvation > 0 时启用防饥饿机制。
    '''
    end_events = list()  # 存储作业结束事件
    next_job_jump = sys.maxsize  # 下一次队列跳转（降级/升级）的时间

    # 主循环：只要有作业事件或可运行作业就继续
    while (len(JOBS.job_events) + len(JOBS.runnable_jobs)) > 0:
        if (len(JOBS.job_events) + len(end_events)) == 0:
            util.print_fn("该集群资源不足以运行作业")
            break

        # 确定下一个事件（开始或结束）
        start_event = None
        start_time = sys.maxsize
        if len(JOBS.job_events) > 0:
            start_event = JOBS.job_events[0]
            start_time = start_event['time']

        end_event = None
        end_time = sys.maxsize
        if len(end_events) > 0:
            end_event = end_events[0]
            end_time = end_event['time']

        event_time = sys.maxsize
        event = dict()
        event['time'] = sys.maxsize
        if end_time < start_time:
            event_time = end_time
            event = end_event
        elif end_time > start_time:
            event_time = start_time
            event = start_event
        elif end_time == start_time and end_time != sys.maxsize:
            event_time = start_time
            event = start_event
            event['end_jobs'] = end_events[0]['end_jobs']

        assert event_time == event['time']

        # 检查是否应先处理队列跳转事件（如降级时间点）
        if event_time > next_job_jump:
            event_time = next_job_jump
            event = dict()

        # 处理作业结束事件
        if 'end_jobs' in event:
            for e_job in event['end_jobs']:
                CLUSTER.release_job_res(e_job)  # 释放资源
                LOG.job_complete(e_job, event_time)  # 记录完成
                JOBS.runnable_jobs.remove(e_job)  # 从可运行列表移除
                JOBS.queues[e_job['q_id']].remove(e_job)  # 从所属队列移除

        # 处理新到达作业
        if 'start_jobs' in event:
            for s_job in event['start_jobs']:
                JOBS.move_to_runnable(s_job)  # 设为可运行
                s_job['q_id'] = 0  # 新作业进入Q0队列
                JOBS.queues[0].append(s_job)  # 加入Q0
                util.print_fn('---- 作业[%d] 已添加' % s_job['job_idx'])
            JOBS.job_events.pop(0)  # 移除已处理的开始事件

        # 更新所有可运行作业的时间信息
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                tmp = int(event_time - rjob['last_check_time'])
                rjob['total_executed_time'] += tmp
                rjob['executed_time'] += tmp  # 用于队列划分
                rjob['last_check_time'] = event_time

                # 计算用于队列划分的时间（考虑GPU数量）
                j_gt = int(rjob['executed_time'] * rjob['num_gpu']) if gputime else int(rjob['executed_time'])
                cur_qid = rjob['q_id']
                # 如果不在最后一个队列，且已执行时间超过当前队列上限，则降级
                if cur_qid < int(JOBS.num_queue - 1):
                    if j_gt >= JOBS.queue_limit[cur_qid]:
                        rjob['q_id'] = int(cur_qid + 1)  # 降级到下一队列
                        JOBS.queues[rjob['q_id']].append(rjob)
                        JOBS.queues[cur_qid].remove(rjob)
                        print("作业 %d 降级到 Q%d" % (rjob['job_idx'], rjob['q_id']))

            elif 'PENDING' == rjob['status']:
                tmp = int(event_time - rjob['last_check_time'])
                rjob['last_check_time'] = event_time
                rjob['pending_time'] += tmp  # 总等待时间
                if rjob['executed_time'] > 0:  # 如果曾运行过
                    rjob['last_pending_time'] += tmp  # 累加本次等待时间

                # 防饥饿机制：如果等待时间过长，提升回Q0
                if solve_starvation > 0 and rjob['q_id'] > 0 and rjob['total_executed_time'] > 0 and rjob['executed_time'] > 0:
                    if rjob['last_pending_time'] >= int(rjob['executed_time'] * solve_starvation):
                        rjob['executed_time'] = 0
                        rjob['last_pending_time'] = 0
                        JOBS.queues[0].append(rjob)
                        JOBS.queues[rjob['q_id']].remove(rjob)
                        rjob['q_id'] = 0
                        rjob['promote'] += 1

            elif 'END' == rjob['status']:
                JOBS.runnable_jobs.remove(rjob)
                pass

        ''' 在每个队列内调度作业（DLAS-PACK策略）'''
        CLUSTER.empty_infra()  # 重置集群资源状态
        run_jobs = list()
        preempt_jobs = list()

        # 遍历每个优先级队列（从高到低）
        for queue in JOBS.queues:
            for job in queue:
                # 使用DLAS-PACK特有的资源检查方法（可能考虑GPU拓扑）
                if CLUSTER.free_gpu_util(job):  # 如果资源足够运行该作业
                    if job['status'] == 'PENDING':
                        run_jobs.append(job)  # 加入运行列表
                    CLUSTER.dlas_pack_get_gpu_util(job)  # 分配资源（扣减）
                else:
                    if job['status'] == 'RUNNING':  # 资源不足且正在运行 -> 抢占
                        preempt_jobs.append(job)
                    continue

        # 执行抢占和运行操作
        for job in preempt_jobs:
            job['status'] = 'PENDING'
            job['preempt'] += 1
        for job in run_jobs:
            job['status'] = 'RUNNING'
            job['resume'] += 1
            if job['start_time'] == sys.maxsize:
                job['start_time'] = event_time

        # 调整队列内作业顺序：将等待作业移到队列末尾（保持FIFO）
        for queue in JOBS.queues:
            pending_job = list()
            for job in queue:
                if job['status'] == 'PENDING':  # 收集所有等待作业
                    pending_job.append(job)
            for job in pending_job:  # 先移除
                queue.remove(job)
            queue.extend(pending_job)  # 再追加到末尾

        # 更新作业结束事件（只记录最早结束的一批作业）
        del end_events[:]
        min_end_time = sys.maxsize
        tmp_end_event = dict()
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                remaining_time = rjob['duration'] - rjob['total_executed_time']
                end_time = int(event_time + remaining_time)
                if end_time < min_end_time:
                    tmp_end_event['time'] = end_time
                    tmp_end_event['end_jobs'] = [rjob]
                    min_end_time = end_time
                elif min_end_time == end_time:
                    tmp_end_event['end_jobs'].append(rjob)
        if min_end_time < sys.maxsize:
            end_events.append(tmp_end_event)

        # 计算下一次队列跳转时间（最早可能发生降级或升级的时间）
        next_job_jump = sys.maxsize
        for rjob in JOBS.runnable_jobs:
            if 'RUNNING' == rjob['status']:
                qid = rjob['q_id']
                if qid < int(JOBS.num_queue - 1):  # 不在最后一队列
                    if gputime:
                        # GPU时间模式：计算达到下一队列阈值所需时间
                        jump_time = int(math.ceil((JOBS.queue_limit[qid] - rjob['executed_time']) / rjob['num_gpu']) + event_time)
                    else:
                        # 墙钟时间模式
                        jump_time = int(JOBS.queue_limit[qid] - rjob['executed_time'] + event_time)
                    if jump_time < next_job_jump:
                        next_job_jump = jump_time

            elif 'PENDING' == rjob['status']:
                # 计算防饥饿机制触发时间（如果启用了）
                if solve_starvation > 0 and rjob['q_id'] > 0 and rjob['total_executed_time'] and rjob['executed_time'] > 0:
                    diff_time = int(rjob['executed_time'] * solve_starvation - rjob['last_pending_time'])
                    if diff_time > 0:
                        jump_time = int(diff_time + event_time)
                        if jump_time < next_job_jump:
                            next_job_jump = jump_time

        # 记录当前时间点的系统状态
        LOG.checkpoint(event_time)


def longest_pending_first_sim_jobs():
    '''
    !!!!!!  无用函数
    新作业具有最高优先级，然后是等待队列中的作业
    作业调度基于其等待时间：等待时间最长的优先
    '''
    pass  # 占位符，表示该函数当前未实现任何逻辑
    while (len(JOBS.job_events) + len(JOBS.pending_jobs)) > 0:  # 当还有事件或等待作业时，循环继续
        if len(JOBS.job_events) == 0:  # 如果没有事件了（但还有等待作业）
            util.print_fn("This cluster is not large enough to run the job")  # 打印错误信息：集群资源不足
            break  # 跳出循环

        event = JOBS.job_events[0]  # 取出最早发生的事件（列表第一个）
        event_time = event['time']  # 获取该事件发生的时间

        # 处理结束的作业：释放GPU资源
        for e_job in event['end_jobs']:  # 遍历该事件中所有结束的作业
            # 从可迁移作业列表中移除（如果存在）—— 此行被注释掉，未启用
            # JOBS.remote_migratable(e_job)

            # 作业完成，释放其占用的资源
            CLUSTER.release_job_res(e_job)  # 释放作业占用的集群资源（如GPU）
            # CLUSTER.release_gpus(e_job)  # 此行被注释，功能同上
            LOG.job_complete(e_job, event_time)  # 记录作业完成日志

        # 处理新到达的作业：先全部加入等待队列
        for s_job in event['start_jobs']:  # 遍历该事件中所有新到达的作业
            JOBS.move_to_pending(s_job)  # 将新作业加入等待队列

        # 更新所有等待作业的等待时间，并按等待时间从长到短排序
        JOBS.update_pending_time(event_time)  # 根据当前事件时间更新每个等待作业的 pending_time
        JOBS.pending_jobs.sort(key = lambda e: e.__getitem__('pending_time'), reverse=True)  # 按等待时间降序排序（最长等待优先）

        # 尝试为等待队列中的作业分配资源（按排序顺序）
        for p_job in JOBS.pending_jobs:  # 遍历已排序的等待作业
            ret = try_get_job_res(p_job)  # 尝试为该作业分配资源（返回True表示成功）
            if ret == True:  # 如果分配成功
                JOBS.remove_from_pending(p_job, event_time)  # 从等待队列中移除
                JOBS.add_job_end_event(p_job)  # 为其添加一个结束事件（根据运行时间计算）
                util.print_fn('----job[%d] starts from pending' % p_job['job_idx'])  # 打印日志：作业从等待队列启动
            else:
                break  # 如果当前作业无法分配资源，由于队列已排序，后续作业也不再尝试（贪心策略）

        # 移除已处理的事件，并对剩余事件按时间重新排序
        JOBS.job_events.pop(0)  # 删除已处理的第一个事件
        JOBS.job_events.sort(key = lambda e: e.__getitem__('time'))  # 按事件时间升序重新排序事件列表

        LOG.checkpoint(event_time)  # 在当前时间点记录系统状态快照


def sim_job_events():
    '''
    模拟作业的开始/结束及GPU分配过程
    从已排序的作业事件列表中取出一个事件处理：
    1. 处理结束的作业（释放资源）
    2. 尝试启动等待队列中的作业
    3. 处理新到达的作业（尝试立即启动，失败则加入等待队列）
    4. 记录日志
    '''
    while (len(JOBS.job_events) + len(JOBS.pending_jobs)) > 0:  # 只要还有事件或等待作业就继续
        if len(JOBS.job_events) == 0:  # 若无事件但仍有等待作业
            util.print_fn("This cluster is not large enough to run the job")  # 打印资源不足提示
            break  # 退出循环

        event = JOBS.job_events[0]  # 获取最早事件
        event_time = event['time']  # 获取事件时间

        # 先处理结束的作业：释放资源并记录完成
        for e_job in event['end_jobs']:
            CLUSTER.release_job_res(e_job)  # 释放作业资源
            LOG.job_complete(e_job, event_time)  # 记录完成日志

        # 再尝试启动等待队列中的作业（按当前顺序）
        for p_job in JOBS.pending_jobs:
            ret = try_get_job_res(p_job)  # 尝试分配资源
            if ret == True:  # 成功
                JOBS.remove_from_pending(p_job, event_time)  # 从等待队列移除
                JOBS.add_job_end_event(p_job)  # 添加结束事件
                util.print_fn('----job[%d] starts from pending' % p_job['job_idx'])  # 打印启动日志
            else:
                break  # 一旦失败，停止尝试后续作业（假设队列已排序）

        # 然后处理新到达的作业
        for s_job in event['start_jobs']:
            ret = try_get_job_res(s_job)  # 尝试立即分配资源
            if ret == False:  # 分配失败
                JOBS.move_to_pending(s_job)  # 加入等待队列
                util.print_fn('----job[%d] move to pending' % s_job['job_idx'])  # 打印进入等待日志
            else:  # 分配成功
                JOBS.add_job_end_event(s_job)  # 添加结束事件
                util.print_fn('----job[%d] starts' % s_job['job_idx'])  # 打印启动日志

        # 对等待队列按所需GPU数量升序排序（小作业优先？但注释说“基于num_gpu排序”）
        JOBS.pending_jobs.sort(key = lambda e: e.__getitem__('num_gpu'))

        # 移除已处理事件，并对剩余事件按时间重新排序
        JOBS.job_events.pop(0)
        JOBS.job_events.sort(key = lambda e: e.__getitem__('time'))

        LOG.checkpoint(event_time)  # 记录当前时间点的系统状态


def sim_gpu_demands():
    '''
    模拟作业的开始/结束及GPU需求（不实际分配资源，仅跟踪需求）
    处理流程：
    1. 结束作业：从GPU作业列表中删除
    2. 新作业：直接启动（不检查资源），记录其结束时间并加入GPU作业列表
    3. 记录GPU需求日志
    '''
    while (len(JOBS.job_events) + len(JOBS.pending_jobs)) > 0:
        if len(JOBS.job_events) == 0:
            util.print_fn("This cluster is not large enough to run the job")
            break
        event = JOBS.job_events[0]
        event_time = event['time']

        # 处理结束的作业：从GPU作业跟踪列表中删除
        for e_job in event['end_jobs']:
            JOBS.delete_gpu_job(e_job)  # 从GPU作业字典中移除该作业

        # 处理新到达的作业：直接视为启动（不检查资源）
        for s_job in event['start_jobs']:
            s_job['end_time'] = s_job['submit_time'] + s_job['duration']  # 计算结束时间
            JOBS.add_job_end_event(s_job)  # 添加结束事件到事件队列
            util.print_fn('----job[%d] starts' % s_job['job_idx'])
            JOBS.add_gpu_job(s_job)  # 将作业加入GPU作业跟踪列表

        # 移除已处理事件，并对剩余事件按时间重新排序
        JOBS.job_events.pop(0)
        JOBS.job_events.sort(key = lambda e: e.__getitem__('time'))

        LOG.checkpoint_gpu_demands(event_time)  # 记录当前时间点的GPU总需求


def cal_r_gittins_index(job_data, a):
    '''
    计算作业的反向Gittins指数（r_gi = P / E，用于调度）
    a: 作业已获得的服务时间（attained-service）
    Gittins指数 = P / E，其中P是剩余完成概率，E是剩余期望时间
    这里返回的是 r_gi = P * 1e6 / E（放大便于比较）
    '''
    ut_delta = JOBS.gittins_delta  # 时间步长（用于离散化计算）

    data = job_data['data']  # 作业持续时间的样本列表（已排序）
    if a > (job_data['data'][-1] - 1):  # 如果已服务时间超过最大可能持续时间
        return 0.0  # 返回0（已完成）
    else:
        # 找到第一个大于a的持续时间样本的索引
        idx = next(x[0] for x in enumerate(data) if x[1] > a)

    next_a = a + ut_delta  # 下一个时间点
    if next_a > (job_data['data'][-1] - 1):
        idx_delta = job_data['num'] - 1  # 超出范围，取最后一个索引
    else:
        idx_delta = next(x[0] for x in enumerate(data) if x[1] > next_a)  # 找到next_a对应的索引

    # 计算在区间 [a, a+delta) 内完成的概率 P
    p = round(((idx_delta - idx) * 1.0) / (job_data['num'] - idx), 5)

    # 计算在区间 [a, a+delta) 内的期望剩余时间 E
    e_sum = sum(data[idx : idx_delta]) + (ut_delta * (job_data['num'] - idx_delta))
    e = round(e_sum / (job_data['num'] - idx), 5)

    # 计算反向Gittins指数（放大1e6倍，避免浮点精度问题）
    r_gi = round(p * 1000000 / e, 4)

    return r_gi


def parse_job_dist():
    '''
    从CSV文件读取作业持续时间分布，用于Gittins调度
    返回包含持续时间数据和对应Gittins指数的字典
    '''
    job_dist_file = os.path.join(os.getcwd(), 'yarn-gput1000.csv')  # 构建文件路径
    fd = open(job_dist_file, 'r')  # 打开文件
    reader = csv.DictReader(fd, delimiter = ',')  # 创建CSV读取器
    durations = list()  # 存储持续时间
    for row in reader:
        durations.append(int(row['duration']))  # 读取每行的'duration'字段并转为整数
    fd.close()  # 关闭文件
    total_len = len(durations)  # 样本总数
    durations.sort()  # 对持续时间排序（升序）
    print("  %s samples are learned" % total_len)  # 打印学习到的样本数量

    job_dict = dict()  # 创建作业分布字典
    job_dict['num'] = total_len  # 样本数量
    job_dict['data'] = durations  # 排序后的持续时间列表

    gi = list()  # 存储每个持续时间对应的Gittins指数
    for v in job_dict['data']:
        gi.append(cal_r_gittins_index(job_dict, int(v-1)))  # 计算每个时间点的r_gi

    job_dict['data'].append(sys.maxsize)  # 添加一个极大值作为哨兵（避免越界）
    gi.append(0.0)  # 对应的Gittins指数为0
    job_dict['gittins'] = gi  # 存储Gittins指数列表

    return job_dict  # 返回作业分布字典


def main():
    # 如果调度策略是'multi-dlas-gpu'，但方案不是'count'，则报错退出
    if FLAGS.schedule == 'multi-dlas-gpu': 
        if FLAGS.scheme != 'count':
            util.print_fn("In Main, multi-dlas-gpu without count")
            exit()

    ''' 解析输入文件 '''
    parse_job_file(FLAGS.trace_file)  # 解析作业轨迹文件
    parse_cluster_spec()  # 解析集群规格（如GPU数量）

    ''' 初始化日志 '''
    LOG.init_log()  # 初始化日志系统

    ''' 准备作业事件 '''
    JOBS.prepare_job_start_events()  # 根据作业提交时间生成初始事件

    # 根据命令行参数FLAGS.schedule选择调度策略并执行对应模拟函数
    if FLAGS.schedule == 'fifo':
        one_queue_fifo_sim_jobs()
    elif FLAGS.schedule == 'fjf':
        fit_first_sim_jobs()
    elif FLAGS.schedule == 'sjf':
        smallest_first_sim_jobs(False)
    elif FLAGS.schedule == 'lpjf':
        longest_pending_first_sim_jobs()
    elif FLAGS.schedule == 'shortest':
        shortest_first_sim_jobs()
    elif FLAGS.schedule == 'shortest-expected':
        JOBS.job_dist_data = parse_job_dist()  # 加载作业持续时间分布
        shortest_first_sim_jobs()
    elif FLAGS.schedule == 'shortest-gpu':
        shortest_first_sim_jobs(True)
    elif FLAGS.schedule == 'dlas':
        JOBS.job_dist_data = parse_job_dist()
        dlas_sim_jobs()
    elif FLAGS.schedule == 'dlas-gpu':
        dlas_sim_jobs(True)
    elif FLAGS.schedule == 'dlas-gpu-gittins':
        JOBS.job_dist_data = parse_job_dist()
        dlas_sim_jobs(True)
    elif FLAGS.schedule == 'dlas-gpu-gittins-1':
        JOBS.job_dist_data = parse_job_dist()
        dlas_sim_jobs(True, 1)
    elif FLAGS.schedule == 'dlas-gpu-gittins-2':
        JOBS.job_dist_data = parse_job_dist()
        dlas_sim_jobs(True, 2)
    elif FLAGS.schedule == 'dlas-gpu-gittins-4':
        JOBS.job_dist_data = parse_job_dist()
        dlas_sim_jobs(True, 4)
    elif FLAGS.schedule == 'dlas-gpu-gittins-8':
        JOBS.job_dist_data = parse_job_dist()
        dlas_sim_jobs(True, 8)
    elif FLAGS.schedule == 'dlas-gpu-pack':
        CLUSTER.init_dlas_pack_gpu()
        dlas_pack_sim_jobs(True)
    elif FLAGS.schedule == 'multi-dlas-gpu':
        multi_dlas_sim_jobs(True)
    elif FLAGS.schedule == 'gittins':
        job_dist_data = parse_job_dist()
        gittins_sim_jobs(job_dist_data, True, True)
    elif FLAGS.schedule == 'dlas-gpu-1':
        dlas_sim_jobs(True,1)
    elif FLAGS.schedule == 'dlas-gpu-2':
        dlas_sim_jobs(True,2)
    elif FLAGS.schedule == 'dlas-gpu-05':
        dlas_sim_jobs(True, 0.5)
    elif FLAGS.schedule == 'dlas-gpu-4':
        dlas_sim_jobs(True, 4)
    elif FLAGS.schedule == 'dlas-gpu-8':
        dlas_sim_jobs(True, 8)
    elif FLAGS.schedule == 'dlas-gpu-10':
        dlas_sim_jobs(True, 10)
    elif FLAGS.schedule == 'dlas-gpu-100':
        dlas_sim_jobs(True, 100)
    elif FLAGS.schedule == 'dlas-gpu-1000':
        dlas_sim_jobs(True, 1000)
    elif FLAGS.schedule == 'gandiva':
        CLUSTER.init_gandiva_nodes()
        gandiva_sim_jobs(True, 1000)
    elif FLAGS.schedule == 'gpu-demands':
        sim_gpu_demands()  # 仅模拟GPU需求，不实际调度
    else:
        one_queue_fifo_sim_jobs()  # 默认使用FIFO策略


if __name__ == '__main__':
    # print('Hello world %d' % 2)  # 示例打印语句（被注释）
    main()  # 程序入口：调用main函数