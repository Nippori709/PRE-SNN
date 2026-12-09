"""Compile the portable C++ CADE kernels."""
import argparse
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler',default='g++')
    parser.add_argument('--output',type=Path,default=ROOT/'build/libcade.so')
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([args.compiler,'-O2','-std=c++17','-shared','-fPIC',
                    str(ROOT/'cpp/cade.cpp'),'-o',str(args.output)],check=True)
    print('CADE library:',args.output)


if __name__=='__main__':main()
