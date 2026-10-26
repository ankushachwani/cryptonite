"""Send one RSA_* command and print the raw lines (debug helper): python3 rsa_cmd.py 'RSA_CHAR'"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import Board
bd = Board(); bd.send(sys.argv[1])
for l in bd.lines_until('END', float(sys.argv[2]) if len(sys.argv) > 2 else 300): print(l)
