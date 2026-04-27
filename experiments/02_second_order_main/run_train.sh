
# # Experiment 2
# python train_task2_3.py --slot_order true --num_traces 200000

# # Experiment 3
# python train_task2_3.py --slot_order false --num_traces 200000

# # Experiment 4
# python train_task4_5.py --slot_order false --num_traces 200000 --pe false --seed 3407

# # Experiment 5
# python train_task4_5.py --slot_order false --num_traces 200000 --pe true --seed 3407




# # Ablation Study on Number of Traces
# python train_task2_3.py --slot_order true --num_traces 100000
# python train_task2_3.py --slot_order true --num_traces 60000

# python train_task4_5.py --slot_order false --num_traces 100000 --pe false --seed 3407
# python train_task4_5.py --slot_order false --num_traces 60000 --pe false --seed 3407

# python train_task4_5.py --slot_order false --num_traces 100000 --pe true --seed 3407
python train_task4_5.py --slot_order false --num_traces 60000 --pe true --seed 3407
