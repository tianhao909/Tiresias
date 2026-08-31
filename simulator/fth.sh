#  fth260117 运行方法 

# python2.7 run_sim.py --cluster_spec=n32g4.csv --print --scheme=yarn --trace_file=480_job.csv --schedule=dlas --log_path=test_1
# python run_sim.py --cluster_spec=n32g4.csv --print --scheme=yarn --trace_file=480_job.csv --schedule=dlas --log_path=test_1
conda activate tiresias

cd /disk2/futianhao/software2/Tiresias/simulator

python run_sim.py --cluster_spec=n32g4.csv --print --scheme=yarn --trace_file=60_job.csv --schedule=dlas --log_path=test_1

python run_sim.py --cluster_spec=n1g8.csv --print --scheme=yarn --trace_file=60_job.csv --schedule=dlas --log_path=test_1

python run_sim.py --cluster_spec=n2g4.csv --print --scheme=yarn --trace_file=60_job.csv --schedule=dlas --log_path=test_1

python run_sim.py --cluster_spec=n2g4.csv --print --scheme=yarn --trace_file=60_job.csv --schedule=dlas-gpu --num_queue=2 --queue_limit=3600 --log_path=test_fth01

python run_sim.py --cluster_spec=n2g4.csv --print --scheme=yarn --trace_file=60_job.csv --schedule=fifo --num_queue=2 --queue_limit=3600 --log_path=fifo_fth02



#  fth260116 安装方法

# conda create -n tiresias python=2.7

# conda activate tiresias

# pip install numpy