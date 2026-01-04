import argparse
import sys
import os
from typing import List

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.fire_detection.synth.generator import SyntheticFireDataGenerator  # new English module


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic fire datasets by selected methods.')
    parser.add_argument('--methods', nargs='+', choices=['method1', 'method2', 'method3', 'method4', 'all'], default=['all'])
    args = parser.parse_args()

    methods: List[str] = args.methods
    if 'all' in methods:
        methods = ['method1', 'method2', 'method3', 'method4']

    gen = SyntheticFireDataGenerator()
    gen.load_data()

    for m in methods:
        if m == 'method1':
            gen.method1_distribution_mapping()
        elif m == 'method2':
            gen.method2_template_matching()
        elif m == 'method3':
            gen.method3_time_series_enhancement()
        elif m == 'method4':
            gen.method4_tgan_synthesis()
        gen.save_synthetic_data(m)

    print('Synthetic data generation finished for:', methods)


if __name__ == '__main__':
    main()


