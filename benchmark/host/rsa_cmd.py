"""Sends one command and prints what comes back: python3 rsa_cmd.py RSA_HW"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import Board
bd = Board(); bd.send(sys.argv[1])
for l in bd.lines_until('END', float(sys.argv[2]) if len(sys.argv) > 2 else 300): print(l)
