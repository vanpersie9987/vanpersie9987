from ast import Return, Tuple, literal_eval
from asyncio import FastChildWatcher
import csv
import math
from curses.panel import bottom_panel
from dbm import dumb
from doctest import FAIL_FAST
from errno import EHWPOISON
from gettext import find
import math
from pdb import run
from platform import node
from posixpath import isabs
from pydoc import plain
import queue
from signal import valid_signals
from sqlite3 import paramstyle
import stat
from termios import CINTR, N_PPP, VTDLY
from tokenize import String, group
from tty import CC
from unicodedata import numeric
from xxlimited import foo
from calendar import c, isleap
from collections import Counter, defaultdict, deque
import collections
from ctypes.wintypes import _ULARGE_INTEGER
from curses import can_change_color, curs_set, intrflush, nonl
from curses.ascii import SI, isalpha, isascii, isdigit, islower, isprint
from decimal import Rounded
import dis
import enum
from functools import cache, cached_property
from inspect import modulesbyfile
from itertools import (
    accumulate,
    combinations,
    count,
    islice,
    pairwise,
    permutations,
    starmap,
)
from locale import DAY_4
from logging import _Level, root
from math import comb, cos, e, fabs, floor, gcd, inf, isqrt, lcm, pi, sqrt, ulp
from mimetypes import init
from multiprocessing import dummy, reduction
from operator import add, is_, le, ne, truediv
from os import eventfd, lseek, minor, name, pread
from pickletools import read_uint1
from queue import PriorityQueue, Queue
from re import A, L, S, T, X, split
import re
from socket import NI_NUMERICSERV
from ssl import VERIFY_X509_TRUSTED_FIRST
from string import ascii_lowercase
from tabnanny import check
from tarfile import tar_filter
from textwrap import indent
import time
from tkinter import LEFT, N, NO, W, Grid
from tkinter.messagebox import RETRY
from token import NL, RIGHTSHIFT
from turtle import (
    RawTurtle,
    Turtle,
    color,
    heading,
    isdown,
    left,
    mode,
    pos,
    position,
    reset,
    right,
    rt,
    st,
    up,
    update,
)
from typing import List, Optional, Self
import heapq
import bisect
from unittest import result
from unittest.util import _count_diff_all_purpose
from wsgiref.simple_server import make_server
from wsgiref.util import guess_scheme, request_uri
from xml.dom import Node
from zoneinfo import reset_tzpath
import copy

# curl https://bootstrap.pypa.io/pip/get-pip.py -o get-pip.py
# sudo python3 get-pip.py
# pip3 install sortedcontainers
from pandas import isnull
from math import integer
from sortedcontainers import SortedDict, SortedList, SortedSet


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


class Node:
    def __init__(self, val=None, children=None):
        self.val = val
        self.children = children


class Node:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None
        self.parent = None


class leetcode_4:
    # 3391. 设计一个高效的层跟踪三维二进制矩阵 (Design a 3D Binary Matrix with Efficient Layer Tracking) --plus
    class Matrix3D:

        def __init__(self, n: int):
            self.g = [[0] * (n * n) for _ in range(n)]
            self.cnts = [0] * n
            self.n = n

        def setCell(self, x: int, y: int, z: int) -> None:
            if self.g[x][y * self.n + z] == 0:
                self.g[x][y * self.n + z] = 1
                self.cnts[x] += 1

        def unsetCell(self, x: int, y: int, z: int) -> None:
            if self.g[x][y * self.n + z] == 1:
                self.g[x][y * self.n + z] = 0
                self.cnts[x] -= 1

        def largestMatrix(self) -> int:
            mx = 0
            res = self.n - 1
            for x in range(self.n - 1, -1, -1):
                if self.cnts[x] > mx:
                    mx = self.cnts[x]
                    res = x
            return res

    # 2524. 子数组的最大频率分数 (Maximum Frequency Score of a Subarray) --plus
    def maxFrequencyScore(self, nums: List[int], k: int) -> int:
        d = defaultdict(int)
        res, s = 0, 0
        MOD = 10**9 + 7
        for i, x in enumerate(nums):
            if d[x]:
                s -= pow(x, d[x], MOD)
            d[x] += 1
            s += pow(x, d[x], MOD)
            if i >= k:
                y = nums[i - k]
                s -= pow(y, d[y], MOD)
                d[y] -= 1
                if d[y]:
                    s += pow(y, d[y], MOD)
            s %= MOD
            if i >= k - 1:
                res = max(res, s)
        return res

    # 3842. 灯泡开关 (Toggle Light Bulbs)
    def toggleLightBulbs(self, bulbs: list[int]) -> list[int]:
        status = [-1] * 101
        for b in bulbs:
            if status[b] == -1:
                status[b] *= -1
            else:
                status[b] ^= 1
        return [i for i, s in enumerate(status) if s > 0]

    # 3843. 频率不同的第一个元素 (First Element with Unique Frequency)
    def firstUniqueFreq(self, nums: List[int]) -> int:
        d = defaultdict(int)
        for x in nums:
            d[x] += 1
        cnts = defaultdict(int)
        for v in d.values():
            cnts[v] += 1
        for x in nums:
            if cnts[d[x]] == 1:
                return x
        return -1

    # 3845. 最大子数组异或值 (Maximum Subarray XOR with Bounded Range) --0-1字典树
    def maxXor(self, nums: list[int], k: int) -> int:
        class trie:
            def __init__(self):
                self.children = [None] * 2
                self.cnt = 0

            def insert(self, x: int):
                node = self
                for i in range(15, -1, -1):
                    bit = x >> i & 1
                    if node.children[bit] is None:
                        node.children[bit] = trie()
                    node = node.children[bit]
                    node.cnt += 1

            def delete(self, x: int):
                node = self
                for i in range(15, -1, -1):
                    bit = x >> i & 1
                    node = node.children[bit]
                    node.cnt -= 1

            def max_xor(self, x: int) -> int:
                res = 0
                node = self
                for i in range(15, -1, -1):
                    bit = x >> i & 1
                    if node.children[bit ^ 1] and node.children[bit ^ 1].cnt:
                        res ^= 1 << i
                        bit ^= 1
                    node = node.children[bit]
                return res

        pre = list(accumulate(nums, xor, initial=0))  # type: ignore
        q_max = deque()
        q_min = deque()
        res = left = 0
        _trie = trie()
        for right, x in enumerate(nums):
            _trie.insert(pre[right])

            while q_max and x >= nums[q_max[-1]]:
                q_max.pop()
            q_max.append(right)

            while q_min and x <= nums[q_min[-1]]:
                q_min.pop()
            q_min.append(right)

            while nums[q_max[0]] - nums[q_min[0]] > k:
                _trie.delete(pre[left])

                if q_max[0] <= left:
                    q_max.popleft()
                if q_min[0] <= left:
                    q_min.popleft()
                left += 1
            res = max(res, _trie.max_xor(pre[right + 1]))
        return res

    # 3263. 将双链表转换为数组 I (Convert Doubly Linked List to Array I) --plus
    def toArray(self, root: "Optional[Node]") -> List[int]:
        res = []
        while root:
            res.append(root.val)
            root = root.next
        return res

    # 582. 杀掉进程 (Kill Process) --plus
    def killProcess(self, pid: List[int], ppid: List[int], kill: int) -> List[int]:
        def dfs(x: int):
            res.append(x)
            for y in g[x]:
                dfs(y)

        g = defaultdict(list)
        for x, fa in zip(pid, ppid):
            if fa:
                g[fa].append(x)
        res = []
        dfs(kill)
        return res

    # 190. 颠倒二进制位 (Reverse Bits)
    def reverseBits(self, n: int) -> int:
        # 没有 O(1) 的库函数，只能用字符串转换代替
        return int(bin(n)[2:].zfill(32)[::-1], 2)

    # 709. 转换成小写字母 (To Lower Case)
    def toLowerCase(self, s: str) -> str:
        return s.lower()

    # 682. 棒球比赛 (Baseball Game)
    def calPoints(self, operations: List[str]) -> int:
        st = []
        for op in operations:
            if op == "+":
                st.append(st[-1] + st[-2])
            elif op == "D":
                st.append(st[-1] * 2)
            elif op == "C":
                st.pop()
            else:
                st.append(int(op))
        return sum(st)

    # 1404. 将二进制表示减到 1 的步骤数 (Number of Steps to Reduce a Number in Binary Representation to One)
    def numSteps(self, s: str) -> int:
        n = int(s, 2)
        res = 0
        while n != 1:
            if n & 1:
                n += 1
            else:
                n >>= 1
            res += 1
        return res

    # 3209. 子数组按位与值为 K 的数目 (Number of Subarrays With AND Value of K) --plus
    def countSubarrays(self, nums: List[int], k: int) -> int:
        def cal(k: int) -> int:
            def add(x: int):
                while x:
                    lb = (x & -x).bit_length() - 1
                    cnts[lb] += 1
                    x &= x - 1

            def sub(x: int):
                while x:
                    lb = (x & -x).bit_length() - 1
                    cnts[lb] -= 1
                    x &= x - 1

            def check(l: int, r: int) -> int:
                res = 0
                for i, x in enumerate(cnts):
                    if x == r - l + 1:
                        res ^= 1 << i
                return res

            cnts = [0] * 30
            left = res = 0
            for right, x in enumerate(nums):
                add(x)
                while check(left, right) < k:
                    sub(nums[left])
                    left += 1
                res += right - left + 1
            return res

        # 按位与 >= k 的子数组个数
        return cal(k) - cal(k + 1)

    # 401. 二进制手表 (Binary Watch)
    def readBinaryWatch(self, turnedOn: int) -> List[str]:
        res = []
        for i in range(1 << 10):
            if i.bit_count() == turnedOn:
                h = i >> 6
                m = i & ((1 << 6) - 1)
                if h >= 12 or m >= 60:
                    continue
                res.append(f"{h}:{m:02d}")
        return res

    # 480. 滑动窗口中位数 (Sliding Window Median)
    def medianSlidingWindow(self, nums: List[int], k: int) -> List[float]:
        res = []
        sl = SortedList()
        for i, x in enumerate(nums):
            sl.add(x)
            if i >= k:
                sl.discard(nums[i - k])
            if i >= k - 1:
                if k & 1:
                    res.append(sl[k // 2])
                else:
                    s = sl[k // 2] + sl[k // 2 - 1]
                    res.append(s / 2)
        return res


# 最近公共祖先（LCA）、倍增算法 边权为1 LCA 模板（节点编号从 0 开始）：
class LcaBinaryLifting:
    def __init__(self, edges: List[List[int]]):
        n = len(edges) + 1
        m = n.bit_length()
        g = [[] for _ in range(n)]
        for x, y in edges:
            # 如果题目的节点编号从 1 开始，改成 x-1 和 y-1
            g[x - 1].append(y - 1)
            g[y - 1].append(x - 1)

        depth = [0] * n
        pa = [[-1] * n for _ in range(m)]

        def dfs(x: int, fa: int) -> None:
            pa[0][x] = fa
            for y in g[x]:
                if y != fa:
                    depth[y] = depth[x] + 1
                    dfs(y, x)

        dfs(0, -1)

        for i in range(m - 1):
            for x in range(n):
                if (p := pa[i][x]) != -1:
                    pa[i + 1][x] = pa[i][p]

        self.depth = depth
        self.pa = pa

    # 返回 node 的第 k 个祖先节点
    # 如果不存在，返回 -1
    def get_kth_ancestor(self, node: int, k: int) -> int:
        pa = self.pa
        for i in range(k.bit_length()):
            if k >> i & 1:
                node = pa[i][node]
                if node < 0:
                    return -1
        return node

    # 返回 x 和 y 的最近公共祖先
    def get_lca(self, x: int, y: int) -> int:
        if self.depth[x] > self.depth[y]:
            x, y = y, x
        # 使 y 和 x 在同一深度
        y = self.get_kth_ancestor(y, self.depth[y] - self.depth[x])
        if y == x:
            return x
        pa = self.pa
        for i in range(len(pa) - 1, -1, -1):
            px, py = pa[i][x], pa[i][y]
            if px != py:
                x, y = px, py  # 同时往上跳 2**i 步
        return pa[0][x]

    # 返回 x 到 y 的距离（最短路长度）
    def get_dis(self, x: int, y: int) -> int:
        return self.depth[x] + self.depth[y] - self.depth[self.get_lca(x, y)] * 2

    # 3559. 给边赋权值的方案数 II (Number of Ways to Assign Edge Weights II) --LCA 最近公共祖先
    def assignEdgeWeights(
        self, edges: List[List[int]], queries: List[List[int]]
    ) -> List[int]:
        lca = self.LcaBinaryLifting(edges)
        MOD = 10**9 + 7
        n = len(edges) + 1
        pow2 = [0] * n
        pow2[0] = 1
        for i in range(1, n):
            pow2[i] = (pow2[i - 1] * 2) % MOD
        res = [0] * len(queries)
        for i, (u, v) in enumerate(queries):
            d = lca.get_dis(u - 1, v - 1)
            if d:
                res[i] = pow2[d - 1]
        return res


# 最近公共祖先（LCA）、倍增算法 带权树 LCA 模板（节点编号从 0 开始）：
class LcaBinaryLifting:
    def __init__(self, edges: List[List[int]]):
        n = len(edges) + 1
        m = n.bit_length()
        g = [[] for _ in range(n)]
        for x, y, w in edges:
            # 如果题目的节点编号从 1 开始，改成 x-1 和 y-1
            g[x].append((y, w))
            g[y].append((x, w))

        depth = [0] * n
        dis = [0] * n  # 如果是无权树（边权为 1），dis 可以去掉，用 depth 代替
        pa = [[-1] * n for _ in range(m)]

        def dfs(x: int, fa: int) -> None:
            pa[0][x] = fa
            for y, w in g[x]:
                if y != fa:
                    depth[y] = depth[x] + 1
                    dis[y] = dis[x] + w
                    dfs(y, x)

        dfs(0, -1)

        for i in range(m - 1):
            for x in range(n):
                if (p := pa[i][x]) != -1:
                    pa[i + 1][x] = pa[i][p]

        self.depth = depth
        self.dis = dis
        self.pa = pa

    # 返回 node 的第 k 个祖先节点
    # 如果不存在，返回 -1
    def get_kth_ancestor(self, node: int, k: int) -> int:
        pa = self.pa
        for i in range(k.bit_length()):
            if k >> i & 1:
                node = pa[i][node]
                if node < 0:
                    return -1
        return node

    # 返回 x 和 y 的最近公共祖先
    def get_lca(self, x: int, y: int) -> int:
        if self.depth[x] > self.depth[y]:
            x, y = y, x
        # 使 y 和 x 在同一深度
        y = self.get_kth_ancestor(y, self.depth[y] - self.depth[x])
        if y == x:
            return x
        pa = self.pa
        for i in range(len(pa) - 1, -1, -1):
            px, py = pa[i][x], pa[i][y]
            if px != py:
                x, y = px, py  # 同时往上跳 2**i 步
        return pa[0][x]

    # 返回 x 到 y 的距离（最短路长度）
    def get_dis(self, x: int, y: int) -> int:
        return self.dis[x] + self.dis[y] - self.dis[self.get_lca(x, y)] * 2

    # 3553. 包含要求路径的最小带权子图 II (Minimum Weighted Subgraph With the Required Paths II) --LCA 最近公共祖先
    def minimumWeight(
        self, edges: List[List[int]], queries: List[List[int]]
    ) -> List[int]:
        lca = self.LcaBinaryLifting(edges)
        return [
            (lca.get_dis(a, b) + lca.get_dis(b, c) + lca.get_dis(c, a)) // 2
            for a, b, c in queries
        ]

    # 696. 计数二进制子串 (Count Binary Substrings)
    def countBinarySubstrings(self, s: str) -> int:
        n = len(s)
        res, j = 0, -1
        pre = 0
        for i, x in enumerate(s):
            if i == n - 1 or x != s[i + 1]:
                c = i - j
                res += min(c, pre)
                pre = c
                j = i
        return res

    # 125. 验证回文串 (Valid Palindrome)
    # LCR 018. 验证回文串
    def isPalindrome(self, s: str) -> bool:
        i, j = 0, len(s) - 1
        while i <= j:
            while i <= j and not s[i].isalnum():
                i += 1
            while i <= j and not s[j].isalnum():
                j -= 1
            if i <= j:
                if not (
                    s[i] == s[j]
                    or s[i].isalpha()
                    and s[j].isalpha
                    and s[i].lower() == s[j].lower()
                ):
                    return False
                i += 1
                j -= 1
        return True

    # 205. 同构字符串 (Isomorphic Strings)
    def isIsomorphic(self, s: str, t: str) -> bool:
        d1 = defaultdict(str)
        d2 = defaultdict(str)
        for a, b in zip(s, t):
            if d1[a] and d1[a] != b or d2[b] and d2[b] != a:
                return False
            d1[a] = b
            d2[b] = a

        return True

    # 423. 从英文中重建数字 (Reconstruct Original Digits from English)
    def originalDigits(self, s: str) -> str:
        cnts = [0] * 26
        for c in s:
            cnts[ord(c) - ord("a")] += 1
        a = []
        for num, d in (
            ("zero", "0"),
            ("wto", "2"),
            ("ufor", "4"),
            ("fvie", "5"),
            ("xsi", "6"),
            ("vseen", "7"),
            ("ghtei", "8"),
            ("one", "1"),
            ("three", "3"),
            ("inne", "9"),
        ):
            c = cnts[ord(num[0]) - ord("a")]
            for x in num:
                cnts[ord(x) - ord("a")] -= c
            a.extend(d * c)
        return "".join(sorted(a))

    # 面试题 17.07. 婴儿名字 (Baby Names LCCI)
    def trulyMostPopular(self, names: List[str], synonyms: List[str]) -> List[str]:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def union(self, p1: int, p2: int):
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if r1 < r2:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        id = 0
        name_cnt = defaultdict(int)
        name_id = defaultdict(int)
        for s in names:
            p = s.find("(")
            name = s[:p]
            cnt = int(s[p + 1 : -1])
            if name not in name_id:
                name_id[name] = id
                id += 1
                name_cnt[name] = cnt
        for syn in synonyms:
            p = syn.index(",")
            a = syn[1:p]
            b = syn[p + 1 : -1]
            if a not in name_id:
                name_id[a] = id
                id += 1
            if b not in name_id:
                name_id[b] = id
                id += 1
        u = union(id)
        for syn in synonyms:
            p = syn.find(",")
            a = syn[1:p]
            b = syn[p + 1 : -1]
            u.union(name_id[a], name_id[b])
        root_names = defaultdict(list)
        for name, id in name_id.items():
            r = u.get_root(id)
            root_names[r].append(name)
        res = []
        for names in root_names.values():
            names.sort()
            cnt = sum(name_cnt[name] for name in names)
            res.append(names[0] + "(" + str(cnt) + ")")
        return res

    # 2102. 序列顺序查询 (Sequentially Ordinal Rank Tracker)
    class SORTracker:

        def __init__(self):
            self.sl = SortedList()
            self.cnt = 0

        def add(self, name: str, score: int) -> None:
            self.sl.add(((-score, name)))

        def get(self) -> str:
            self.cnt += 1
            return self.sl[self.cnt - 1][1]

    # 761. 特殊的二进制字符串 (Special Binary String)
    def makeLargestSpecial(self, s: str) -> str:
        if len(s) <= 2:
            return s
        left = 0
        diff = 0
        res = []
        for i, x in enumerate(s):
            if x == "1":
                diff += 1
            else:
                diff -= 1
                if diff == 0:
                    res.append("1" + self.makeLargestSpecial(s[left + 1 : i]) + "0")
                    left = i + 1
        res.sort(reverse=True)
        return "".join(res)

    # 669. 修剪二叉搜索树 (Trim a Binary Search Tree)
    def trimBST(
        self, root: Optional[TreeNode], low: int, high: int
    ) -> Optional[TreeNode]:
        if root is None:
            return None
        if root.val < low:
            return self.trimBST(root.right, low, high)
        if root.val > high:
            return self.trimBST(root.left, low, high)
        root.left = self.trimBST(root.left, low, high)
        root.right = self.trimBST(root.right, low, high)
        return root

    # 2038. 如果相邻两个颜色均相同则删除当前颜色 (Remove Colored Pieces if Both Neighbors are the Same Color)
    def winnerOfGame(self, colors: str) -> bool:
        cnts = [0] * 2
        c = 0
        for i, x in enumerate(colors):
            c += 1
            if i == len(colors) - 1 or x != colors[i + 1]:
                cnts[ord(x) - ord("A")] += max(c - 2, 0)
                c = 0
        return cnts[0] > cnts[1]

    # 1945. 字符串转化后的各位数字之和 (Sum of Digits of String After Convert)
    def getLucky(self, s: str, k: int) -> int:
        def _sum(x: int) -> int:
            s = 0
            while x:
                s += x % 10
                x //= 10
            return s

        x = sum(_sum(ord(c) - ord("a") + 1) for c in s)
        k -= 1
        while k and x >= 10:
            x = _sum(x)
            k -= 1
        return x

    # 面试题 17.20. 连续中值 (Continuous Median LCCI)
    class MedianFinder:

        def __init__(self):
            """
            initialize your data structure here.
            """
            self.sl = SortedList()

        def addNum(self, num: int) -> None:
            self.sl.add(num)

        def findMedian(self) -> float:
            n = len(self.sl)
            if n & 1:
                return self.sl[n // 2]
            return (self.sl[n // 2 - 1] + self.sl[n // 2]) / 2

    # 2271. 毯子覆盖的最多白色砖块数 (Maximum White Tiles Covered by a Carpet)
    def maximumWhiteTiles(self, tiles: List[List[int]], carpetLen: int) -> int:
        tiles.sort()
        res, left = 0, 0
        s = 0
        for right, (start, end) in enumerate(tiles):
            s += end - start + 1
            while tiles[left][1] < tiles[right][1] - carpetLen + 1:
                s -= tiles[left][1] - tiles[left][0] + 1
                left += 1
            extra = (
                tiles[left][1]
                - max(tiles[right][1] - carpetLen + 1, tiles[left][0])
                + 1
            )
            res = max(res, s - (tiles[left][1] - tiles[left][0] + 1) + extra)
        return res

    # 189. 轮转数组 (Rotate Array)
    def rotate(self, nums: List[int], k: int) -> None:
        """
        Do not return anything, modify nums in-place instead.
        """
        n = len(nums)
        k %= n
        if k == 0:
            return
        a = nums[-k:] + nums[: n - k]
        for i, x in enumerate(a):
            nums[i] = x

    # 675. 为高尔夫比赛砍树 (Cut Off Trees for Golf Event)
    def cutOffTree(self, forest: List[List[int]]) -> int:
        def bfs(x0: int, y0: int, x1: int, y1: int) -> int:
            vis = [[False] * n for _ in range(m)]
            vis[x0][y0] = True
            q = deque()
            q.append((x0, y0, 0))
            while q:
                x, y, d = q.popleft()
                if x == x1 and y == y1:
                    return d
                for dx, dy in (0, 1), (0, -1), (1, 0), (-1, 0):
                    nx, ny = x + dx, y + dy
                    if (
                        0 <= nx < m
                        and 0 <= ny < n
                        and forest[nx][ny] != 0
                        and not vis[nx][ny]
                    ):
                        vis[nx][ny] = True
                        q.append((nx, ny, d + 1))
            return inf

        a = []
        m, n = len(forest), len(forest[0])
        for i in range(m):
            for j in range(n):
                if forest[i][j] > 1:
                    a.append((forest[i][j], i, j))
        # 从 (0, 0) 出发
        a.append((0, 0, 0))
        a.sort()
        res = 0
        for (_, x0, y0), (_, x1, y1) in pairwise(a):
            d = bfs(x0, y0, x1, y1)
            if d == inf:
                return -1
            res += d
        return res

    # 1156. 单字符重复子串的最大长度 (Swap For Longest Repeated Character Substring)
    def maxRepOpt1(self, text: str) -> int:
        def cal(x: int, cnt: int) -> int:
            a = []
            i = 0
            n = len(text)
            while i < n:
                id = ord(text[i]) - ord("a")
                if id != x:
                    i += 1
                    continue
                j = i
                while j < n and text[j] == text[i]:
                    j += 1
                a.append((i, j - 1))
                i = j
            res = 0
            for (s0, t0), (s1, t1) in pairwise(a):
                if s1 - t0 == 2:
                    if cnt == t0 - s0 + 1 + t1 - s1 + 1:
                        return cnt
                    res = max(res, t0 - s0 + 1 + t1 - s1 + 1 + 1)
                else:
                    res = max(res, t1 - s1 + 1 + 1, t0 - s0 + 1 + 1)
            return res

        cnts = [0] * 26
        res, c = 0, 0
        for i, x in enumerate(text):
            cnts[ord(x) - ord("a")] += 1
            c += 1
            if i == len(text) - 1 or x != text[i + 1]:
                res = max(res, c)
                c = 0
        for i, cnt in enumerate(cnts):
            if cnt:
                res = max(res, cal(i, cnt))
        return res

    # 168. Excel 表列名称 (Excel Sheet Column Title)
    def convertToTitle(self, columnNumber: int) -> str:
        res = []
        while columnNumber:
            columnNumber -= 1
            d, m = divmod(columnNumber, 26)
            res.append(chr(m + ord("A")))
            columnNumber = d
        return "".join(res[::-1])

    # 762. 二进制表示中质数个计算置位 (Prime Number of Set Bits in Binary Representation)
    def countPrimeSetBits(self, left: int, right: int) -> int:
        def cal(x: int) -> int:
            @cache
            def dfs(i: int, j: int, is_limit: bool) -> int:
                def is_prime(x: int) -> bool:
                    for m in range(2, isqrt(x) + 1):
                        if x % m == 0:
                            return False
                    return x > 1

                if i == n:
                    return is_prime(j)
                res = 0
                up = int(s[i]) if is_limit else 1
                for d in range(up + 1):
                    res += dfs(i + 1, j + d, is_limit and up == d)
                return res

            s = bin(x)[2:]
            n = len(s)
            return dfs(0, 0, True)

        return cal(right) - cal(left - 1)

    # 762. 二进制表示中质数个计算置位 (Prime Number of Set Bits in Binary Representation)
    def countPrimeSetBits(self, left: int, right: int) -> int:
        def is_prime(x: int) -> bool:
            for m in range(2, isqrt(x) + 1):
                if x % m == 0:
                    return False
            return x > 1

        res = 0
        for x in range(left, right + 1):
            if is_prime(x.bit_count()):
                res += 1
        return res

    # 989. 数组形式的整数加法 (Add to Array-Form of Integer)
    def addToArrayForm(self, num: List[int], k: int) -> List[int]:
        i = len(num) - 1
        carry = 0
        res = []
        while i >= 0 or k or carry:
            carry += (k % 10) + (num[i] if i >= 0 else 0)
            k //= 10
            i -= 1
            res.append(carry % 10)
            carry //= 10
        return res[::-1]

    # 1991. 找到数组的中间位置 (Find the Middle Index in Array)
    def findMiddleIndex(self, nums: List[int]) -> int:
        s = sum(nums)
        left = 0
        for i, x in enumerate(nums):
            s -= x
            if s == left:
                return i
            left += x
        return -1

    # 1002. 查找共用字符 (Find Common Characters)
    def commonChars(self, words: List[str]) -> List[str]:
        cnts = [inf] * 26
        for word in words:
            cur_cnts = [0] * 26
            for w in word:
                cur_cnts[ord(w) - ord("a")] += 1
            for i, c in enumerate(cur_cnts):
                cnts[i] = min(cnts[i], c)
        res = []
        for i, c in enumerate(cnts):
            x = chr(ord("a") + i)
            res.extend(c * x)
        return res

    # 1030. 距离顺序排列矩阵单元格 (Matrix Cells in Distance Order)
    def allCellsDistOrder(
        self, rows: int, cols: int, rCenter: int, cCenter: int
    ) -> List[List[int]]:
        a = []
        for i in range(rows):
            for j in range(cols):
                d = abs(i - rCenter) + abs(j - cCenter)
                a.append((d, i, j))
        a.sort()
        return [[i, j] for _, i, j in a]

    # 116. 填充每个节点的下一个右侧节点指针 (Populating Next Right Pointers in Each Node)
    def connect(self, root: "Optional[Node]") -> "Optional[Node]":
        def dfs(x: "Optional[Node]", depth: int):
            if x is None:
                return
            if d[depth]:
                d[depth][-1].next = x
            d[depth].append(x)
            dfs(x.left, depth + 1)
            dfs(x.right, depth + 1)

        d = defaultdict(list)
        dfs(root, 0)
        return root

    # 2078. 两栋颜色不同且距离最远的房子 (Two Furthest Houses With Different Colors)
    def maxDistance(self, colors: List[int]) -> int:
        n = len(colors)
        res = 0
        for i in range(n - 1, 0, -1):
            if colors[0] != colors[i]:
                res = i
                break
        for i in range(n - 1):
            if colors[i] != colors[-1]:
                res = max(res, n - 1 - i)
                break
        return res

    # 2265. 统计值等于子树平均值的节点数 (Count Nodes Equal to Average of Subtree)
    def averageOfSubtree(self, root: TreeNode) -> int:
        def dfs(root: TreeNode) -> tuple:
            if root is None:
                return (0, 0)
            s0, c0 = dfs(root.left)
            s1, c1 = dfs(root.right)
            s = s0 + s1 + root.val
            x = c0 + c1 + 1
            if root.val == s // x:
                nonlocal res
                res += 1
            return (s, x)

        res = 0
        dfs(root)
        return res

    # 433. 最小基因变化 (Minimum Genetic Mutation)
    def minMutation(self, startGene: str, endGene: str, bank: List[str]) -> int:
        if startGene == endGene:
            return 0
        s = set(bank)
        if endGene not in s:
            return -1
        s.discard(startGene)
        vis = set()
        q = deque()
        q.append((startGene, 0))
        while q:
            x, d = q.popleft()
            if x == endGene:
                return d
            for i, c in enumerate(x):
                for j in ("A", "C", "G", "T"):
                    if j != c:
                        cur = x[:i] + j + x[i + 1 :]
                        if cur in s and cur not in vis:
                            vis.add(cur)
                            q.append((cur, d + 1))
        return -1

    # 面试题 17.19. 消失的两个数字 (Missing Two LCCI)
    def missingTwo(self, nums: List[int]) -> List[int]:
        n = len(nums)
        xor = (n + 1) ^ (n + 2)
        for i, x in enumerate(nums, start=1):
            xor ^= i ^ x
        lb = (xor & -xor).bit_length() - 1
        res = [0] * 2
        res[(n + 1) >> lb & 1] ^= n + 1
        res[(n + 2) >> lb & 1] ^= n + 2
        for i, x in enumerate(nums, start=1):
            res[x >> lb & 1] ^= x
            res[i >> lb & 1] ^= i
        return res

    # 1288. 删除被覆盖区间 (Remove Covered Intervals)
    def removeCoveredIntervals(self, intervals: List[List[int]]) -> int:
        intervals.sort(key=lambda o: (o[0], -o[1]))
        n = len(intervals)
        res = n
        right_max = intervals[0][1]
        for i in range(1, n):
            if intervals[i][1] <= right_max:
                res -= 1
            right_max = max(right_max, intervals[i][1])
        return res

    # 1816. 截断句子 (Truncate Sentence)
    def truncateSentence(self, s: str, k: int) -> str:
        a = s.split(" ")
        return " ".join(a[:k])

    # 1980. 找出不同的二进制字符串 (Find Unique Binary String)
    def findDifferentBinaryString(self, nums: List[str]) -> str:
        return "".join(str(int(x[i]) ^ 1) for i, x in enumerate(nums))

    # 1893. 检查是否区域内所有整数都被覆盖 (Check if All the Integers in a Range Are Covered)
    def isCovered(self, ranges: List[List[int]], left: int, right: int) -> bool:
        ranges.sort()
        i, n = 0, len(ranges)
        while i < n:
            l = ranges[i][0]
            r = ranges[i][1]
            j = i
            while j < n and ranges[j][0] <= r + 1:
                r = max(r, ranges[j][1])
                j += 1
            if l <= left <= right <= r:
                return True
            i = j
        return False

    # 1893. 检查是否区域内所有整数都被覆盖 (Check if All the Integers in a Range Are Covered)
    def isCovered(self, ranges: List[List[int]], left: int, right: int) -> bool:
        diff = [0] * (right + 1)
        for l, r in ranges:
            if l < right + 1:
                diff[l] += 1
            if r + 1 < right + 1:
                diff[r + 1] -= 1
        c = 0
        for i, d in enumerate(diff):
            c += d
            if left <= i <= right and c <= 0:
                return False
        return True

    # 1893. 检查是否区域内所有整数都被覆盖 (Check if All the Integers in a Range Are Covered)
    def isCovered(self, ranges: List[List[int]], left: int, right: int) -> bool:
        m = 0
        for l, r in ranges:
            m |= ((1 << (r + 1)) - 1) ^ ((1 << l) - 1)
        r = ((1 << (right + 1)) - 1) ^ ((1 << left) - 1)
        return m & r == r

    # 2194. Excel 表中某个范围内的单元格 (Cells in a Range on an Excel Sheet)
    def cellsInRange(self, s: str) -> List[str]:
        res = []
        x0 = ord(s[0]) - ord("A")
        x1 = ord(s[3]) - ord("A")
        y0 = int(s[1])
        y1 = int(s[-1])
        for i in range(x0, x1 + 1):
            s0 = chr(i + ord("A"))
            for j in range(y0, y1 + 1):
                s1 = str(j)
                res.append(s0 + s1)
        return res

    # 424. 替换后的最长重复字符 (Longest Repeating Character Replacement)
    def characterReplacement(self, s: str, k: int) -> int:
        res, left = 0, 0
        cnts = [0] * 26
        mx = 0
        for right, x in enumerate(s):
            id = ord(x) - ord("A")
            cnts[id] += 1
            mx = max(mx, cnts[id])
            while right - left + 1 - mx > k:
                left_id = ord(s[left]) - ord("A")
                cnts[left_id] -= 1
                left += 1
            res = max(res, right - left + 1)
        return res

    # 面试题 01.02. 判定是否互为字符重排 (Check Permutation LCCI)
    def CheckPermutation(self, s1: str, s2: str) -> bool:
        return Counter(s1) == Counter(s2)

    # 3847. 计算比赛分数差 (Find the Score Difference in a Game)
    def scoreDifference(self, nums: List[int]) -> int:
        res = [0] * 2
        id = 0
        for i, x in enumerate(nums):
            id ^= x & 1
            if (i + 1) % 6 == 0:
                id ^= 1
            res[id] += x
        return res[0] - res[1]

    # 3848. 阶数数字排列 (Check Digitorial Permutation)
    def isDigitorialPermutation(self, n: int) -> bool:
        mul = [1] * 10
        for i in range(2, 10):
            mul[i] = mul[i - 1] * i
        cnts = [0] * 10
        s = 0
        while n:
            n, m = divmod(n, 10)
            s += mul[m]
            cnts[m] += 1
        while s:
            s, m = divmod(s, 10)
            cnts[m] -= 1
        return cnts == [0] * 10

    # 3849. 重新排列后的最大按位异或值 (Maximum Bitwise XOR After Rearrangement)
    def maximumXor(self, s: str, t: str) -> str:
        cnts = [0] * 2
        for c in t:
            cnts[int(c)] += 1
        res = []
        for c in s:
            x = int(c)
            if cnts[x ^ 1]:
                res.append("1")
                cnts[x ^ 1] -= 1
            else:
                res.append("0")
                cnts[x] -= 1
        return "".join(res)

    # 3850. 统计结果等于 K 的序列数目 (Count Sequences to K)
    def countSequences(self, nums: List[int], k: int) -> int:
        @cache
        def dfs(i: int, j0: int, j1: int) -> int:
            if i == n:
                return j1 * k == j0
            if j0 * suf[i] < j1 * k:
                return 0
            return (
                dfs(i + 1, j0, j1)
                + dfs(i + 1, j0 * nums[i], j1)
                + dfs(i + 1, j0, j1 * nums[i])
            )

        n = len(nums)
        suf = [0] * n
        suf[-1] = nums[-1]
        for i in range(n - 2, -1, -1):
            suf[i] = suf[i + 1] * nums[i]
        return dfs(0, 1, 1)

    # 1461. 检查一个字符串是否包含所有长度为 K 的二进制子串 (Check If a String Contains All Binary Codes of Size K)
    def hasAllCodes(self, s: str, k: int) -> bool:
        if len(s) - k + 1 < 1 << k:
            return False
        _set = set()
        u = (1 << k) - 1
        v = 0
        for i, x in enumerate(s):
            v = (v << 1) ^ int(x)
            v &= u
            if i >= k - 1:
                _set.add(v)
        return len(_set) == 1 << k

    # 2357. 使数组中所有元素都等于零 (Make Array Zero by Subtracting Equal Amounts)
    def minimumOperations(self, nums: List[int]) -> int:
        return len(set(nums) - {0})

    # 2531. 使字符串中不同字符的数目相等 (Make Number of Distinct Characters Equal)
    def isItPossible(self, word1: str, word2: str) -> bool:
        cnt1 = [0] * 26
        cnt2 = [0] * 26
        c1 = 0
        c2 = 0
        for c in word1:
            cnt1[ord(c) - ord("a")] += 1
            if cnt1[ord(c) - ord("a")] == 1:
                c1 += 1
        for c in word2:
            cnt2[ord(c) - ord("a")] += 1
            if cnt2[ord(c) - ord("a")] == 1:
                c2 += 1
        for i in range(26):
            if cnt1[i] == 0:
                continue
            for j in range(26):
                if cnt2[j] == 0:
                    continue
                # 交换
                cnt2[i] += 1
                cnt1[i] -= 1
                if cnt2[i] == 1:
                    c2 += 1
                if cnt1[i] == 0:
                    c1 -= 1

                cnt1[j] += 1
                cnt2[j] -= 1
                if cnt1[j] == 1:
                    c1 += 1
                if cnt2[j] == 0:
                    c2 -= 1
                if c1 == c2:
                    return True

                # 还原
                cnt2[i] -= 1
                cnt1[i] += 1
                if cnt2[i] == 0:
                    c2 -= 1
                if cnt1[i] == 1:
                    c1 += 1

                cnt1[j] -= 1
                cnt2[j] += 1
                if cnt1[j] == 0:
                    c1 -= 1
                if cnt2[j] == 1:
                    c2 += 1
        return False

    # 1239. 串联字符串的最大长度 (Maximum Length of a Concatenated String with Unique Characters)
    def maxLength(self, arr: List[str]) -> int:
        @cache  # 当数据范围较小时，去掉记忆化，速度更快 （也就是回溯）
        def dfs(i: int, j: int) -> int:
            if i == n:
                return 0
            res = dfs(i + 1, j)
            if a[i] & j == 0:
                res = max(res, dfs(i + 1, j | a[i]) + a[i].bit_count())
            return res

        a = []
        for s in arr:
            m = 0
            for x in s:
                if m >> (ord(x) - ord("a")) & 1:
                    m = -1
                    break
                m |= 1 << (ord(x) - ord("a"))
            if m != -1:
                a.append(m)
        n = len(a)
        return dfs(0, 0)

    # 1346. 检查整数及其两倍数是否存在 (Check If N and Its Double Exist)
    def checkIfExist(self, arr: List[int]) -> bool:
        s = set()
        for x in arr:
            if x * 2 in s or x & 1 == 0 and x // 2 in s:
                return True
            s.add(x)
        return False

    # 668. 乘法表中第k小的数 (Kth Smallest Number in Multiplication Table)
    def findKthNumber(self, m: int, n: int, k: int) -> int:
        def check(x: int) -> int:
            i, j = 0, n - 1
            cnt = 0
            while i < m and j >= 0:
                if (i + 1) * (j + 1) <= x:
                    cnt += j + 1
                    i += 1
                else:
                    j -= 1
            return cnt

        left = 1
        right = m * n
        while left <= right:
            mid = left + ((right - left) >> 1)
            if check(mid) >= k:
                right = mid - 1
            else:
                left = mid + 1
        return right + 1

    # 2467. 树上最大得分和路径 (Most Profitable Path in a Tree)
    def mostProfitablePath(
        self, edges: List[List[int]], bob: int, amount: List[int]
    ) -> int:
        def dfs_from_bob(x: int, fa: int, t: int) -> bool:
            if x == 0:
                d[x] = t
                return True
            for y in g[x]:
                if y != fa:
                    if dfs_from_bob(y, x, t + 1):
                        d[x] = t
                        return True
            return False

        def dfs_from_alice(x: int, fa: int, t: int) -> int:
            s = 0
            if t < d[x]:
                s += amount[x]
            elif t == d[x]:
                s += amount[x] // 2
            mx = -inf
            for y in g[x]:
                if y != fa:
                    mx = max(mx, dfs_from_alice(y, x, t + 1))
            return s + (mx if mx > -inf else 0)

        n = len(amount)
        g = [[] for _ in range(n)]
        for u, v in edges:
            g[u].append(v)
            g[v].append(u)
        # bob节点到0节点的距离
        d = [inf] * n
        dfs_from_bob(bob, -1, 0)
        return dfs_from_alice(0, -1, 0)

    # 1022. 从根到叶的二进制数之和 (Sum of Root To Leaf Binary Numbers)
    def sumRootToLeaf(self, root: Optional[TreeNode]) -> int:
        def dfs(node: Optional[TreeNode], x: int) -> int:
            if node is None:
                return 0
            x = (x << 1) | node.val
            if node.left is None and node.right is None:
                return x
            return dfs(node.left, x) + dfs(node.right, x)

        return dfs(root, 0)

    # 2437. 有效时间的数目 (Number of Valid Clock Times)
    def countTime(self, time: str) -> int:
        def check(s: str) -> bool:
            for a, b in zip(s, time):
                if b == "?":
                    continue
                if a != b:
                    return False
            return True

        res = 0
        for h in range(24):
            for m in range(60):
                if check(f"{h:02d}:{m:02d}"):
                    res += 1
        return res

    # 771. 宝石与石头 (Jewels and Stones)
    def numJewelsInStones(self, jewels: str, stones: str) -> int:
        m = [0] * 2
        for x in jewels:
            m[ord(x) >> 5 & 1] |= 1 << (ord(x) & 31)
        return sum(m[ord(x) >> 5 & 1] >> (ord(x) & 31) & 1 for x in stones)

    # 1125. 最小的必要团队 (Smallest Sufficient Team)
    def smallestSufficientTeam(
        self, req_skills: List[str], people: List[List[str]]
    ) -> List[int]:
        @cache
        def dfs(i: int, j: int) -> int:
            if j == u:
                return 0
            if i == n:
                return inf
            return min(dfs(i + 1, j), dfs(i + 1, j | a[i]) + 1)

        def make_ans(i: int, j: int, s: int):
            if j == u:
                return
            if dfs(i + 1, j) == s:
                make_ans(i + 1, j, s)
                return
            res.append(i)
            make_ans(i + 1, j | a[i], s - 1)

        d = defaultdict(int)
        for i, x in enumerate(req_skills):
            d[x] = i
        u = (1 << len(req_skills)) - 1
        a = []
        for p in people:
            m = 0
            for x in p:
                m |= 1 << d[x]
            a.append(m)
        n = len(a)
        _min = dfs(0, 0)
        res = []
        make_ans(0, 0, _min)
        return res

    # 434. 字符串中的单词数 (Number of Segments in a String)
    def countSegments(self, s: str) -> int:
        return len(s.strip().split())

    # 766. 托普利茨矩阵 (Toeplitz Matrix)
    def isToeplitzMatrix(self, matrix: List[List[int]]) -> bool:
        m, n = len(matrix), len(matrix[0])
        for i in range(m):
            for j in range(n):
                if i and j and matrix[i][j] != matrix[i - 1][j - 1]:
                    return False
        return True

    # 2058. 找出临界点之间的最小和最大距离 (Find the Minimum and Maximum Number of Nodes Between Critical Points)
    def nodesBetweenCriticalPoints(self, head: Optional[ListNode]) -> List[int]:
        # 上一个值
        pre_val = 0
        # 上一个合法的位置
        pre_ok_pos = -inf
        first_ok_pos = -1
        cur_pos = 0
        res = [inf, -inf]
        while head:
            if (
                pre_val
                and head.next
                and (
                    head.next.val < head.val > pre_val
                    or head.next.val > head.val < pre_val
                )
            ):
                res[0] = min(res[0], cur_pos - pre_ok_pos)
                pre_ok_pos = cur_pos
                if first_ok_pos == -1:
                    first_ok_pos = cur_pos
                res[1] = cur_pos - first_ok_pos
            pre_val = head.val
            head = head.next
            cur_pos += 1
        return [-1, -1] if res[0] == inf else res

    # 334. 递增的三元子序列 (Increasing Triplet Subsequence)
    def increasingTriplet(self, nums: List[int]) -> bool:
        n = len(nums)
        pre_min = [0] * n
        pre_min[0] = nums[0]
        for i in range(1, n):
            pre_min[i] = min(nums[i], pre_min[i - 1])
        suf_max = nums[-1]
        for i in range(n - 2, 0, -1):
            if pre_min[i - 1] < nums[i] < suf_max:
                return True
            suf_max = max(suf_max, nums[i])
        return False

    # 2145. 统计隐藏数组数目 (Count the Hidden Sequences)
    def numberOfArrays(self, differences: List[int], lower: int, upper: int) -> int:
        l = lower
        r = upper
        for d in differences:
            l += d
            r += d
            if r < lower or l > upper:
                return 0
            l = max(l, lower)
            r = min(r, upper)
        return r - l + 1

    # 1521. 找到最接近目标值的函数值 (Find a Value of a Mysterious Function Closest to Target)
    def closestToTarget(self, arr: List[int], target: int) -> int:
        def add(x: int):
            while x:
                lb = (x & -x).bit_length() - 1
                cnts[lb] += 1
                x &= x - 1

        def sub(x: int):
            while x:
                lb = (x & -x).bit_length() - 1
                cnts[lb] -= 1
                x &= x - 1

        def check(l: int, r: int) -> int:
            res = 0
            for i, c in enumerate(cnts):
                if r - l + 1 == c:
                    res ^= 1 << i
            return res

        L = 20
        cnts = [0] * L
        left = 0
        res = inf
        for right, x in enumerate(arr):
            add(x)
            while left <= right:
                cur = check(left, right)
                res = min(res, abs(cur - target))
                if cur >= target:
                    break
                sub(arr[left])
                left += 1
            if res == 0:
                break
        return res

    # 面试题 01.05. 一次编辑 (One Away LCCI)
    def oneEditAway(self, first: str, second: str) -> bool:
        @cache
        def dfs(i: int, j: int, k: bool) -> bool:
            if i == m and j == n:
                return True
            if i == m or j == n:
                return i == j and not k
            if not k and (
                dfs(i + 1, j, True) or dfs(i, j + 1, True) or dfs(i + 1, j + 1, True)
            ):
                return True
            if first[i] == second[j] and dfs(i + 1, j + 1, k):
                return True
            return False

        m, n = len(first), len(second)
        if abs(m - n) > 1:
            return False
        return dfs(0, 0, False)

    # 15. 三数之和 (3Sum)
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        res = []
        for i, x in enumerate(nums):
            if x > 0:
                break
            if i and x == nums[i - 1]:
                continue
            left = i + 1
            right = len(nums) - 1
            while left < right:
                if nums[right] + nums[left] + x > 0:
                    right -= 1
                elif nums[right] + nums[left] + x < 0:
                    left += 1
                else:
                    res.append((x, nums[left], nums[right]))
                    while left < right and nums[left] == nums[left + 1]:
                        left += 1
                    while left < right and nums[right] == nums[right - 1]:
                        right -= 1
                    left += 1
                    right -= 1
        return res

    # 886. 可能的二分法 (Possible Bipartition)
    def possibleBipartition(self, n: int, dislikes: List[List[int]]) -> bool:
        def dfs(x: int, color: int) -> bool:
            vis[x] = color
            for y in g[x]:
                if vis[y] != -1:
                    if vis[y] != color ^ 1:
                        return False
                    continue
                if not dfs(y, color ^ 1):
                    return False
            return True

        g = [[] for _ in range(n)]
        for u, v in dislikes:
            g[u - 1].append(v - 1)
            g[v - 1].append(u - 1)
        vis = [-1] * n
        for i in range(n):
            if vis[i] == -1 and not dfs(i, 0):
                return False
        return True

    # 886. 可能的二分法 (Possible Bipartition)
    def possibleBipartition(self, n: int, dislikes: List[List[int]]) -> bool:
        def bfs(x: int) -> bool:
            vis[x] = 0
            q = deque()
            q.append((x, 0))
            while q:
                x, color = q.popleft()
                for y in g[x]:
                    if vis[y] != -1:
                        if vis[y] != color ^ 1:
                            return False
                        continue
                    vis[y] = color ^ 1
                    q.append((y, color ^ 1))
            return True

        g = [[] for _ in range(n)]
        for u, v in dislikes:
            g[u - 1].append(v - 1)
            g[v - 1].append(u - 1)
        vis = [-1] * n
        for i in range(n):
            if vis[i] == -1 and not bfs(i):
                return False
        return True

    # 477. 汉明距离总和 (Total Hamming Distance)
    def totalHammingDistance(self, nums: List[int]) -> int:
        res = 0
        for i in range(30, -1, -1):
            cnts = [0] * 2
            for x in nums:
                cnts[x >> i & 1] += 1
            res += cnts[0] * cnts[1]
        return res

    # 1680. 连接连续二进制数字 (Concatenation of Consecutive Binary Numbers)
    def concatenatedBinary(self, n: int) -> int:
        # 把下面代码放在外面可加速
        MX = 10**5 + 1
        a = [0] * MX
        MOD = 10**9 + 7
        for i in range(1, MX):
            l = i.bit_length()
            a[i] = ((a[i - 1] << l) | i) % MOD
        return a[n]

    # LCP 01. 猜数字 (Guess Numbers)
    def game(self, guess: List[int], answer: List[int]) -> int:
        return sum(x ^ y == 0 for x, y in zip(guess, answer))

    # LCP 62. 交通枢纽
    def transportationHub(self, path: List[List[int]]) -> int:
        s = set()
        indegree = defaultdict(int)
        outdegree = defaultdict(int)
        for u, v in path:
            s.add(u)
            s.add(v)
            indegree[v] += 1
            outdegree[u] += 1
        for _, v in path:
            if indegree[v] == len(s) - 1 and v not in outdegree:
                return v
        return -1

    # 1689. 十-二进制数的最少数目 (Partitioning Into Minimum Number Of Deci-Binary Numbers)
    def minPartitions(self, n: str) -> int:
        return max(int(x) for x in n)

    # 3852. 不同频率的最小数对 (Smallest Pair With Different Frequencies)
    def minDistinctFreqPair(self, nums: list[int]) -> list[int]:
        d = defaultdict(int)
        for x in nums:
            d[x] += 1
        a = [(k, v) for k, v in d.items()]
        a.sort()
        i = 0
        n = len(a)
        while i < n:
            j = i
            while j < n and a[j][1] == a[i][1]:
                j += 1
            if j == n:
                return [-1, -1]
            return [a[i][0], a[j][0]]

    # 3853. 合并靠近字符 (Merge Close Characters)
    def mergeCharacters(self, s: str, k: int) -> str:
        res = []
        last = defaultdict(lambda: -inf)
        for x in s:
            if len(res) - last[x] > k:
                last[x] = len(res)
                res.append(x)
        return "".join(res)

    # 3854. 使数组奇偶交替的最少操作 (Minimum Operations to Make Array Parity Alternating)
    def makeParityAlternating(self, nums: List[int]) -> List[int]:
        def cal(t: int) -> List[int]:
            op = 0
            mn, mx = inf, -inf
            for i, x in enumerate(nums):
                if (x - i) & 1 != t:
                    op += 1
                    if x == _min:
                        x += 1
                    elif x == _max:
                        x -= 1
                mn = min(mn, x)
                mx = max(mx, x)
            return [op, max(mx - mn, 1)]

        n = len(nums)
        if n == 1:
            return [0, 0]
        _max, _min = max(nums), min(nums)
        return min(cal(0), cal(1))

    # 3855. 给定范围内 K 位数字之和 (Sum of K-Digit Numbers in a Range)
    def sumOfNumbers(self, l: int, r: int, k: int) -> int:
        MOD = 1_000_000_007
        m = r - l + 1
        return (
            (l + r)
            * m
            * (pow(10, k, MOD) - 1)
            * pow(18, -1, MOD)
            * pow(m, k - 1, MOD)
            % MOD
        )

    # 3856. 移除尾部元音字母 (Trim Trailing Vowels)
    def trimTrailingVowels(self, s: str) -> str:
        i = len(s) - 1
        while i >= 0 and s[i] in "aeiou":
            i -= 1
        return s[0 : i + 1]

    # 3857. 拆分到 1 的最小总代价 (Minimum Cost to Split into Ones)
    def minCost(self, n: int) -> int:
        # 把下面代码放在外面可加速
        @cache
        def dfs(n: int) -> int:
            if n == 1:
                return 0
            res = inf
            for x in range(1, n // 2 + 1):
                res = min(res, dfs(x) + dfs(n - x) + x * (n - x))
            return res

        return dfs(n)

    # 3859. 统计包含 K 个不同整数的子数组 (Count Subarrays With K Distinct Integers)
    def countSubarrays(self, nums: list[int], k: int, m: int) -> int:
        def cal(limit_k: int) -> int:
            d = defaultdict(int)
            ge_m = 0
            res = left = 0
            for x in nums:
                d[x] += 1
                if d[x] == m:
                    ge_m += 1

                while len(d) >= limit_k and ge_m >= k:
                    out = nums[left]
                    if d[out] == m:
                        ge_m -= 1
                    d[out] -= 1
                    if d[out] == 0:
                        del d[out]
                    left += 1
                res += left
            return res

        return cal(k) - cal(k + 1)

    # 1536. 排布二进制网格的最少交换次数 (Minimum Swaps to Arrange a Binary Grid)
    def minSwaps(self, grid: List[List[int]]) -> int:
        n = len(grid)
        a = []
        for i in range(n):
            for j in range(n - 1, -1, -1):
                if grid[i][j] != 0:
                    a.append(n - 1 - j)
                    break
            else:
                a.append(n)
        res = 0
        for i in range(n):
            need_zeros = n - i - 1
            for j in range(i, n):
                if a[j] >= need_zeros:
                    res += j - i
                    a[i + 1 : j + 1] = a[i:j]
                    break
            else:
                return -1
        return res

    # 1545. 找出第 N 个二进制字符串中的第 K 位 (Find Kth Bit in Nth Binary String)
    def findKthBit(self, n: int, k: int) -> str:
        def invert(x: str) -> str:
            return "1" if x == "0" else "0"

        if k == 1:
            return "0"
        mid = 1 << (n - 1)
        if mid == k:
            return "1"
        if k < mid:
            return self.findKthBit(n - 1, k)
        k = (mid << 1) - k
        return invert(self.findKthBit(n - 1, k))

    # 1582. 二进制矩阵中的特殊位置 (Special Positions in a Binary Matrix)
    def numSpecial(self, mat: List[List[int]]) -> int:
        m, n = len(mat), len(mat[0])
        row = [0] * m
        col = [0] * n
        for i in range(m):
            for j in range(n):
                row[i] += mat[i][j]
                col[j] += mat[i][j]
        res = 0
        for i in range(m):
            if row[i] == 1:
                for j in range(n):
                    if mat[i][j] and col[j] == 1:
                        res += 1
        return res

    # 1758. 生成交替二进制字符串的最少操作数 (Minimum Changes To Make Alternating Binary String)
    def minOperations(self, s: str) -> int:
        def cal(t: int) -> int:
            return sum(((i - int(s[i])) & 1) ^ t for i in range(len(s)))

        return min(cal(0), cal(1))

    # 1784. 检查二进制字符串字段 (Check if Binary String Has at Most One Segment of Ones)
    def checkOnesSegment(self, s: str) -> bool:
        return "01" not in s

    # 1888. 使二进制字符串字符交替的最少反转次数 (Minimum Number of Flips to Make the Binary String Alternating)
    def minFlips(self, s: str) -> List[int]:
        def cal_suf(t: int) -> int:
            suf = [0] * n
            suf[-1] = int(int(s[-1]) != t)
            t ^= 1
            for i in range(n - 2, -1, -1):
                if int(s[i]) != t:
                    suf[i] = suf[i + 1] + 1
                else:
                    suf[i] = suf[i + 1]
                t ^= 1
            return suf

        def cal_pre(t: int) -> int:
            pre = [0] * n
            for i, x in enumerate(s):
                if i:
                    pre[i] = pre[i - 1] + (((i - int(x)) & 1) ^ t)
                else:
                    pre[i] = ((i - int(x)) & 1) ^ t
            return pre

        n = len(s)
        # 期望末尾填1，以suf_1[i]开始的后缀变成交替，需要修改的次数
        suf_1 = cal_suf(1)
        # 期望末尾填0，以suf_0[i]开始的后缀变成交替，需要修改的次数
        suf_0 = cal_suf(0)

        # 期望首位填1，以pre_1[i]结尾的前缀变成交替，需要修改的次数
        pre_1 = cal_pre(1)
        # 期望首位填0，以pre_0[i]结尾的前缀变成交替，需要修改的次数
        pre_0 = cal_pre(0)
        res = min(suf_1[0], suf_0[0])
        if res == 0:
            return res
        for i in range(1, n):
            res = min(res, suf_1[i] + pre_0[i - 1])
            res = min(res, suf_0[i] + pre_1[i - 1])
            if res == 0:
                return res
        return res

    # 3861. 容量最小的箱子 (Minimum Capacity Box)
    def minimumIndex(self, capacity: list[int], itemSize: int) -> int:
        res = -1
        mn = inf
        for i, x in enumerate(capacity):
            if mn > x >= itemSize:
                res = i
                mn = x
        return res

    # 3862. 找出最小平衡下标 (Find the Smallest Balanced Index)
    def smallestBalancedIndex(self, nums: list[int]) -> int:
        n = len(nums)
        s = sum(nums)
        right_mul = [inf] * n
        right_mul[-1] = 1
        for i in range(n - 2, -1, -1):
            mul = nums[i + 1] * right_mul[i + 1]
            if mul > s:
                break
            right_mul[i] = mul
        left_s = 0
        for i, x in enumerate(nums):
            if left_s == right_mul[i]:
                return i
            left_s += x
        return -1

    # 3863. 将一个字符串排序的最小操作次数 (Minimum Operations to Sort a String)
    def minOperations(self, s: str) -> int:
        d = defaultdict(int)
        mn, mx = "z", "a"
        f = True
        for i, x in enumerate(s):
            d[x] += 1
            mn = min(mn, x)
            mx = max(mx, x)
            if i and x < s[i - 1]:
                f = False
        # 单调不减
        if f:
            return 0
        if len(s) == 2:
            return -1
        if s[0] == mn or s[-1] == mx:
            return 1
        if s[0] == mx and s[-1] == mn and d[mn] == 1 and d[mx] == 1:
            return 3
        return 2

    # 3864. 划分二进制字符串的最小费用 (Minimum Cost to Partition a Binary String)
    def minCost(self, s: str, encCost: int, flatCost: int) -> int:
        a = [int(x) for x in s]
        n = len(s)
        a = list(accumulate(a, initial=0))

        def dfs(i: int, j: int) -> int:
            res = flatCost if a[j] - a[i] == 0 else (j - i) * (a[j] - a[i]) * encCost
            if (j - i) % 2 == 0:
                res = min(res, dfs(i, (j + i) // 2) + dfs((j + i) // 2, j))
            return res

        return dfs(0, n)

    # 1431. 拥有最多糖果的孩子 (Kids With the Greatest Number of Candies)
    def kidsWithCandies(self, candies: List[int], extraCandies: int) -> List[bool]:
        mx = max(candies)
        return [x + extraCandies >= mx for x in candies]

    # 1415. 长度为 n 的开心字符串中字典序第 k 小的字符串 (The k-th Lexicographical String of All Happy Strings of Length n)
    def getHappyString(self, n: int, k: int) -> str:
        def dfs(i: chr) -> bool:
            if len(path) == n:
                res.append("".join(path))
                return len(res) == k
            for j in "abc":
                if i != j:
                    path.append(j)
                    if dfs(j):
                        return True
                    path.pop()
            return False

        path = []
        res = []
        return res[-1] if dfs("d") else ""

    # 3866. 找到第一个唯一偶数 (First Unique Even Element)
    def firstUniqueEven(self, nums: list[int]) -> int:
        cnts = [0] * 101
        for x in nums:
            if x & 1 == 0:
                cnts[x] += 1
        for x in nums:
            if x & 1 == 0 and cnts[x] == 1:
                return x
        return -1

    # 3867. 数对的最大公约数之和 (Sum of GCD of Formed Pairs)
    def gcdSum(self, nums: list[int]) -> int:
        n = len(nums)
        mx = 0
        prefixGcd = [0] * n
        for i, x in enumerate(nums):
            mx = max(mx, x)
            prefixGcd[i] = gcd(x, mx)
        prefixGcd.sort()
        return sum(gcd(prefixGcd[i], prefixGcd[n - i - 1]) for i in range(n // 2))

    # 3868. 通过交换使数组相等的最小花费 (Minimum Cost to Equalize Arrays Using Swaps)
    def minCost(self, nums1: list[int], nums2: list[int]) -> int:
        cnts = defaultdict(int)
        for x in nums1:
            cnts[x] += 1
        for x in nums2:
            cnts[x] += 1
        for c in cnts.values():
            if c & 1:
                return -1
        cnts1 = defaultdict(int)
        cnts2 = defaultdict(int)
        for x in nums1:
            cnts1[x] += 1
        for x in nums2:
            cnts2[x] += 1
        a = 0
        b = 0
        for k, v in cnts1.items():
            mn = min(v, cnts2[k])
            v -= mn
            cnts2[k] -= mn
            if v:
                a += v
            if cnts2[k]:
                b += cnts2[k]
            del cnts2[k]
        for c in cnts2.values():
            b += c
        res = 0
        mn = min(a, b)
        res += mn // 2
        a -= mn
        b -= mn
        res += a // 2 + b // 2
        return res

    # 3869. 统计区间内奇妙数的数目 (Count Fancy Numbers in a Range)
    def countFancy(self, l: int, r: int) -> int:
        def check_ok(x: int) -> bool:
            _s = str(x)
            return all(a < b for a, b in pairwise(_s)) or all(
                a > b for a, b in pairwise(_s)
            )

        MX = 15 * 9 + 1
        # s_ok[i] 表示 i 的各位和，是否为严格递增或严格递减的
        s_ok = [False] * MX
        for i in range(MX):
            s_ok[i] = check_ok(i)

        def cal(x: int) -> int:
            @cache
            def dfs(
                i: int, j: int, last: int, inc: int, is_limit: bool, is_num: bool
            ) -> int:
                if i == n:
                    return is_num and (inc != 0 or s_ok[j])
                res = 0
                if not is_num:
                    res = dfs(i + 1, j, last, inc, False, False)
                up = int(s[i]) if is_limit else 9
                for d in range(0 if is_num else 1, up + 1):
                    # 之前未填过数
                    if not is_num:
                        res += dfs(i + 1, j + d, d, inc, is_limit and up == d, True)
                    # 之前填了1个数
                    elif inc == 2:
                        nxt_inc = 1 if d > last else (-1 if d < last else 0)
                        res += dfs(i + 1, j + d, d, nxt_inc, is_limit and up == d, True)
                    else:
                        nxt_inc = 0
                        if d > last and inc == 1:
                            nxt_inc = 1
                        elif d < last and inc == -1:
                            nxt_inc = -1
                        res += dfs(i + 1, j + d, d, nxt_inc, is_limit and up == d, True)
                return res

            s = str(x)
            n = len(s)
            # 第i位, 数位和j, 上一位数填的数last, 此数字严格递增 inc == 1, 此数字严格递减 inc == -1, 此数字非严格递增或递减 inc == 0
            # dfs(i, j, last, inc, is_limit, is_num)
            return dfs(0, 0, 0, 2, True, False)

        return cal(r) - cal(l - 1)

    # 1878. 矩阵中最大的三个菱形和 (Get Biggest Three Rhombus Sums in a Grid)
    def getBiggestThree(self, grid: List[List[int]]) -> List[int]:
        m, n = len(grid), len(grid[0])
        res = [-1, -1, -1]
        for i in range(m):
            for j in range(n):
                # 枚举 (i, j) 为中心点的菱形
                mn = min(i, j, n - 1 - j, m - 1 - i)
                for d in range(mn + 1):
                    x = 0
                    if d == 0:
                        x = grid[i][j]
                    else:
                        i0, jl, jr = i - d, j, j
                        for r in range(i0, i + 1):
                            if jl != jr:
                                x += grid[r][jl] + grid[r][jr]
                            else:
                                x += grid[r][jl]
                            jl -= 1
                            jr += 1
                        i0, jl, jr = i + d, j, j
                        for r in range(i0, i, -1):
                            if jl != jr:
                                x += grid[r][jl] + grid[r][jr]
                            else:
                                x += grid[r][jl]
                            jl -= 1
                            jr += 1
                    if x in res:
                        continue
                    if x > res[0]:
                        res[2] = res[1]
                        res[1] = res[0]
                        res[0] = x
                    elif x > res[1]:
                        res[2] = res[1]
                        res[1] = x
                    elif x > res[2]:
                        res[2] = x
        while res and res[-1] == -1:
            res.pop()
        return res

    # 3870. 统计范围内的逗号 (Count Commas in Range)
    # 3871. 统计范围内的逗号 II (Count Commas in Range II)
    def countCommas(self, n: int) -> int:
        @cache
        def dfs(i: int, j: int, is_limit: bool, is_num: bool) -> int:
            if i == l:
                return is_num and (j - 1) // 3
            res = 0
            if not is_num:
                res = dfs(i + 1, j, False, False)
            up = int(s[i]) if is_limit else 9
            for d in range(0 if is_num else 1, up + 1):
                res += dfs(i + 1, j + 1, is_limit and up == d, True)
            return res

        s = str(n)
        l = len(s)
        return dfs(0, 0, True, False)

    # 3870. 统计范围内的逗号 (Count Commas in Range)
    # 3871. 统计范围内的逗号 II (Count Commas in Range II) --贡献法
    def countCommas(self, n: int) -> int:
        x = 1000
        res = 0
        while x <= n:
            res += n - x + 1
            x *= 1000
        return res

    # 1727. 重新排列后的最大子矩阵 (Largest Submatrix With Rearrangements)
    def largestSubmatrix(self, matrix: List[List[int]]) -> int:
        _, n = len(matrix), len(matrix[0])
        res = 0
        heights = [0] * n
        for row in matrix:
            for j, x in enumerate(row):
                if x:
                    heights[j] += 1
                else:
                    heights[j] = 0
            hs = sorted(heights)
            for j, x in enumerate(hs):
                res = max(res, (n - j) * x)
        return res

    # 3873. 添加一个点后可激活的最大点数 (Maximum Points Activated with One Addition)
    def maxActivated(self, points: list[list[int]]) -> int:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                if self.is_connected(p1, p2):
                    return
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        id = n = len(points)
        d1 = defaultdict(int)
        d2 = defaultdict(int)
        for x, _ in points:
            if x not in d1:
                d1[x] = id
                id += 1
        for _, y in points:
            if y not in d2:
                d2[y] = id
                id += 1
        u = union(id)
        for i, (x, y) in enumerate(points):
            u.union(i, d1[x])
            u.union(i, d2[y])
        cnts = defaultdict(int)
        for i in range(n):
            r = u.get_root(i)
            cnts[r] += 1
        res = [0, 0]
        for x in cnts.values():
            if x >= res[0]:
                res[1] = res[0]
                res[0] = x
            elif x >= res[1]:
                res[1] = x
        return res[0] + res[1] + 1

    # 1886. 判断矩阵经轮转后是否一致 (Determine Whether Matrix Can Be Obtained By Rotation)
    def findRotation(self, mat: List[List[int]], target: List[List[int]]) -> bool:
        def rotate(a: List[List[int]]):
            for i in range(n):
                for j in range(i):
                    a[i][j], a[j][i] = a[j][i], a[i][j]
            for r in a:
                r.reverse()

        n = len(mat)
        c = 0
        while c < 4:
            if all(x == y for x, y in zip(mat, target)):
                return True
            c += 1
            # 旋转90度
            rotate(mat)
        return False

    # 3876. 构造奇偶一致的数组 I (Construct Uniform Parity Array I)
    def uniformArray(self, _: list[int]) -> bool:
        return True

    # 3877. 构造奇偶一致的数组 II (Construct Uniform Parity Array II)
    def uniformArray(self, nums1: list[int]) -> bool:
        mn = [inf] * 2
        for x in nums1:
            mn[x & 1] = min(mn[x & 1], x)
        return mn[1] == inf or mn[1] < mn[0]

    # 3878. 达到目标异或值的最少删除次数 (Minimum Removals to Achieve Target XOR)
    def minRemovals(self, nums: List[int], target: int) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i < 0:
                return 0 if j == 0 else inf
            return min(dfs(i - 1, j) + 1, dfs(i - 1, j ^ nums[i]))

        n = len(nums)
        res = dfs(n - 1, target)
        return res if res <= n else -1

    # 69. x 的平方根 (Sqrt(x))
    def mySqrt(self, x: int) -> int:
        left = 0
        right = x
        while left <= right:
            mid = left + ((right - left) >> 1)
            if mid * mid <= x:
                left = mid + 1
            else:
                right = mid - 1
        return left - 1

    # 2458. 移除子树后的二叉树高度 (Height of Binary Tree After Subtree Removal Queries)
    def treeQueries(self, root: Optional[TreeNode], queries: List[int]) -> List[int]:
        def dfs(node: Optional[TreeNode], depth: int, rest_h: int):
            if node is None:
                return 0
            total[node.val] = rest_h
            dfs(node.left, depth + 1, max(rest_h, depth + 1 + heights[node.right]))
            dfs(node.right, depth + 1, max(rest_h, depth + 1 + heights[node.left]))

        def dfs_height(node: Optional[TreeNode]) -> int:
            if node is None:
                return 0
            heights[node] = 1 + max(dfs_height(node.left), dfs_height(node.right))
            return heights[node]

        heights = defaultdict(int)
        dfs_height(root)
        total = [0] * (len(heights) + 1)
        dfs(root, -1, 0)
        for i, q in enumerate(queries):
            queries[i] = total[q]
        return queries

    # 2139. 得到目标值的最少行动次数 (Minimum Moves to Reach Target Score)
    def minMoves(self, target: int, maxDoubles: int) -> int:
        res = 0
        while target != 1 and maxDoubles:
            res += 1
            if target & 1:
                target -= 1
            else:
                target >>= 1
                maxDoubles -= 1
        return res + target - 1

    # 891. 子序列宽度之和 (Sum of Subsequence Widths)
    def sumSubseqWidths(self, nums: List[int]) -> int:
        n = len(nums)
        pow2 = [0] * n
        pow2[0] = 1
        MOD = 10**9 + 7
        for i in range(1, n):
            pow2[i] = pow2[i - 1] * 2 % MOD
        nums.sort()
        res = 0
        for i, x in enumerate(nums):
            res += (pow2[i] - pow2[n - 1 - i]) * x
            res %= MOD
        return res

    # 3880. 两个值之间的最小绝对差值 (Minimum Absolute Difference Between Two Values)
    def minAbsoluteDifference(self, nums: list[int]) -> int:
        d = inf
        pre = [-inf] * 2
        for i, x in enumerate(nums):
            if x:
                x -= 1
                d = min(d, i - pre[x ^ 1])
                pre[x] = i
        return d if d != inf else -1

    # 3882. 网格图中最小异或路径 (Minimum XOR Path in a Grid)
    def minCost(self, grid: list[list[int]]) -> int:
        @cache
        def dfs(i: int, j: int, k: int) -> int:
            if i < 0 or j < 0:
                return inf
            k ^= grid[i][j]
            if i == 0 and j == 0:
                return k
            res = inf
            for di, dj in (-1, 0), (0, -1):
                res = min(res, dfs(i + di, j + dj, k))
                if res == 0:
                    break
            return res

        m, n = len(grid), len(grid[0])
        res = dfs(m - 1, n - 1, 0)
        dfs.cache_clear()
        return res

    # 3881. 恰好看到 K 个人的方向选择 (Direction Assignments with Exactly K Visible People)
    def countVisiblePeople(self, n: int, _: int, k: int) -> int:
        MOD = 10**9 + 7
        return comb(n - 1, k) * 2 % MOD

    # 3883. 统计满足数位和数组的非递减数组数目 (Count Non Decreasing Arrays With Given Digit Sums)
    def countArrays(self, digitSum: list[int]) -> int:
        d = [[] for _ in range(51)]
        for x in range(5001):
            s = sum(int(c) for c in str(x))
            if s <= 50:
                d[s].append(x)
        MOD = 10**9 + 7
        n = len(digitSum)
        f = [1] * len(d[digitSum[-1]])
        for i in range(n - 2, -1, -1):
            if len(f) == 0:
                return 0
            x = digitSum[i]
            g = [0] * len(d[x])
            j = len(d[x]) - 1
            k = len(f) - 1
            s = 0
            while j >= 0:
                while k >= 0 and d[digitSum[i + 1]][k] >= d[x][j]:
                    s += f[k]
                    s %= MOD
                    k -= 1
                g[j] = s
                j -= 1
            f = g
        return sum(f) % MOD

    # 3884. 双端字符匹配 (First Matching Character From Both Ends)
    def firstMatchingIndex(self, s: str) -> int:
        n = len(s)
        for i in range((n + 1) // 2):
            if s[i] == s[n - 1 - i]:
                return i
        return -1

    # 3886. 可排序整数求和 (Sum of Sortable Integers)
    def sortableIntegers(self, nums: list[int]) -> int:
        def check(d: int) -> bool:
            pre_mx = -inf
            for i in range(0, n, d):
                c = 0
                mx = -inf
                for j in range(i, i + d):
                    if nums[j] < pre_mx:
                        return False
                    mx = max(mx, nums[j])
                    if j > i and nums[j] < nums[j - 1]:
                        c += 1
                        if c > 1:
                            return False
                if not (c == 0 or nums[i] >= nums[i + d - 1]):
                    return False
                pre_mx = mx
            return True

        n = len(nums)
        a = []
        for i in range(1, isqrt(n) + 1):
            if n % i == 0:
                a.append(i)
                if i * i != n:
                    a.append(n // i)
        return sum(d for d in a if check(d))

    # 3885. 设计事件管理器 (Design Event Manager) --懒更新
    class EventManager:

        def __init__(self, events: list[list[int]]):
            self.id_to_priority = defaultdict(lambda: -1)
            self.q = []
            heapq.heapify(self.q)
            for eventId, priority in events:
                self.id_to_priority[eventId] = priority
                heapq.heappush(self.q, (-priority, eventId))

        def updatePriority(self, eventId: int, newPriority: int) -> None:
            self.id_to_priority[eventId] = newPriority
            heapq.heappush(self.q, (-newPriority, eventId))

        def pollHighest(self) -> int:
            while self.q:
                priority, eventId = heapq.heappop(self.q)
                if self.id_to_priority[eventId] == -priority:
                    del self.id_to_priority[eventId]
                    return eventId
            return -1

    # 3887. 增量偶权环查询 (Incremental Even-Weighted Cycle Queries)
    def numberOfEdgesAdded(self, n: int, edges: List[List[int]]) -> int:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                if self.is_connected(p1, p2):
                    return
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r1] += 1

        res = 0
        _union = union(n * 2)
        for u, v, w in edges:
            # u、v 不连通 ：flag == -1
            # u、v 连通、相同颜色 ：flag == 0
            # u、v 连通、不同颜色 ：flag == 1
            flag = -1
            if _union.is_connected(u, v):
                flag = 0
            elif _union.is_connected(u, v + n):
                flag = 1
            if flag >= 0 and flag != w:
                continue
            res += 1
            if w == 0:
                _union.union(u, v)
                _union.union(u + n, v + n)
            else:
                _union.union(u, v + n)
                _union.union(u + n, v)
        return res

    # 2751. 机器人碰撞 (Robot Collisions)
    def survivedRobotsHealths(
        self, positions: List[int], healths: List[int], directions: str
    ) -> List[int]:
        robots = sorted(zip(positions, healths, directions, range(len(positions))))
        st = []
        for _, h, d, id in robots:
            if d == "R":
                st.append((h, "R", id))
            else:
                while st and st[-1][1] == "R":
                    _h, _, _id = st.pop()
                    if _h == h:
                        break
                    if _h > h:
                        st.append((_h - 1, "R", _id))
                        break
                    h -= 1
                else:
                    st.append((h, "L", id))
        return [h for h, _, _ in sorted(st, key=lambda x: x[-1])]

    # 2778. 特殊元素平方和 (Sum of Squares of Special Elements)
    def sumOfSquares(self, nums: List[int]) -> int:
        return sum(x * x for i, x in enumerate(nums, start=1) if len(nums) % i == 0)

    # 2087. 网格图中机器人回家的最小代价 (Minimum Cost Homecoming of a Robot in a Grid)
    def minCost(
        self,
        startPos: List[int],
        homePos: List[int],
        rowCosts: List[int],
        colCosts: List[int],
    ) -> int:
        res = 0
        r = sorted([startPos[0], homePos[0]])
        res += sum(rowCosts[i] for i in range(r[0], r[1] + 1))
        res -= rowCosts[startPos[0]]
        c = sorted([startPos[1], homePos[1]])
        res += sum(colCosts[i] for i in range(c[0], c[1] + 1))
        res -= colCosts[startPos[1]]
        return res

    # 3889. 镜像频次距离 (Mirror Frequency Distance)
    def mirrorFrequency(self, s: str) -> int:
        res = 0
        d = defaultdict(int)
        for x in s:
            d[x] += 1
        for x in s:
            if x in d:
                m = None
                if x.isalpha():
                    m = (chr)((25 - (ord(x) - ord("a"))) + ord("a"))
                else:
                    m = (chr)((9 - (ord(x) - ord("0"))) + ord("0"))
                res += abs(d[x] - d[m])
                del d[x]
                del d[m]
        return res

    # 3890. 可由多种立方和构造的整数 (Integers With Multiple Sum of Two Cubes)
    def findGoodIntegers(self, n: int) -> list[int]:
        d = defaultdict(int)
        for i in range(1, 1001):
            if i * i * i > n:
                break
            for j in range(i, 1001):
                m = i * i * i + j * j * j
                if m > n:
                    break
                d[m] += 1
        return sorted(k for k, v in d.items() if v >= 2)

    # 3891. 最大化特殊下标数目的最少增加次数 (Minimum Increase to Maximize Special Indices)
    def minIncrease(self, nums: List[int]) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i >= n - 1:
                return 0
            res = dfs(i + 2, j) + max(0, max(nums[i - 1], nums[i + 1]) - nums[i] + 1)
            if j == 0 and n & 1 == 0:
                res = min(res, dfs(i + 1, 1))
            return res

        n = len(nums)
        return dfs(1, 0)

    # 3892. 产生至少 K 个峰值的最少操作次数 (Minimum Operations to Achieve At Least K Peaks)
    def minOperations(self, nums: list[int], k: int) -> int:
        @cache
        def dfs(i: int, j: int, s: bool) -> int:
            if j >= k:
                return 0
            if i >= n or k - j > (n - i) // 2 + ((n - i) & 1 and (not s)):
                return inf
            return min(
                dfs(i + 1, j, s),
                dfs(i + 2, j + 1, s or i == 0)
                + max(0, max(nums[i - 1], nums[(i + 1) % n]) - nums[i] + 1),
            )

        n = len(nums)
        t = n // 2
        if k > t:
            return -1
        cnt = 0
        for i in range(n):
            if nums[i - 1] < nums[i] > nums[(i + 1) % n]:
                cnt += 1
        if cnt >= k:  # 优化：已经有至少 k 个峰值了，无需操作
            return 0
        # dfs(i, j, c) 表示以i为中心点，j表已经构造了j个特殊下标，c表示位置0是否被选过
        res = dfs(0, 0, False)
        dfs.cache_clear()
        return res

    # 874. 模拟行走机器人 (Walking Robot Simulation)
    def robotSim(self, commands: List[int], obstacles: List[List[int]]) -> int:
        d = set(map(tuple, obstacles))
        x = y = res = 0
        # 0 北 1 东 2 南 3 西
        di = [0, 1, 0, -1]
        dj = [1, 0, -1, 0]
        d_idx = 0
        for c in commands:
            if c == -2:
                d_idx = (d_idx + 3) % 4
            elif c == -1:
                d_idx = (d_idx + 1) % 4
            else:
                for _ in range(c):
                    x += di[d_idx]
                    y += dj[d_idx]
                    if (x, y) in d:
                        x -= di[d_idx]
                        y -= dj[d_idx]
                        break
                res = max(res, x * x + y * y)
        return res

    # 2069. 模拟行走机器人 II (Walking Robot Simulation II)
    class Robot:

        def __init__(self, width: int, height: int):
            self.width = width
            self.height = height
            self.x = 0
            self.y = 0
            self.d_idx = 0
            # 0 东 1 北 2 西 3 南
            self.di = [1, 0, -1, 0]
            self.dj = [0, 1, 0, -1]
            self.dirs = ["East", "North", "West", "South"]
            self.perimeter = 2 * (width + height) - 4

        def step(self, num: int) -> None:
            num %= self.perimeter
            while num:
                # 需要走多少步能到边界
                need = 0
                if self.d_idx == 0:
                    need = self.width - 1 - self.x
                elif self.d_idx == 1:
                    need = self.height - 1 - self.y
                elif self.d_idx == 2:
                    need = self.x
                else:
                    need = self.y
                if need == 0:
                    # 转向
                    self.d_idx = (self.d_idx + 1) % 4
                _min = min(num, need)
                self.x += self.di[self.d_idx] * _min
                self.y += self.dj[self.d_idx] * _min
                num -= _min
            if self.x == 0 and self.y == 0:
                self.d_idx = 3

        def getPos(self) -> List[int]:
            return [self.x, self.y]

        def getDir(self) -> str:
            return self.dirs[self.d_idx]

    # 3894. 交通信号灯的颜色 (Traffic Signal Color)
    def trafficSignal(self, timer: int) -> str:
        if timer == 0:
            return "Green"
        if timer == 30:
            return "Orange"
        return "Red" if 30 <= timer <= 90 else "Invalid"

    # 3895. 统计数字出现总次数 (Count Digit Appearances)
    def countDigitOccurrences(self, nums: list[int], digit: int) -> int:
        res = 0
        for x in nums:
            while x:
                x, m = divmod(x, 10)
                if m == digit:
                    res += 1
        return res

    # 3896. 将数组转换为交替质数数组的最少操作次数 (Minimum Operations to Transform Array into Alternating Prime)
    def minOperations(self, nums: list[int]) -> int:
        MX = 10**5 + 50
        primes = [True] * MX
        primes[0] = primes[1] = False
        for i in range(2, MX):
            if primes[i]:
                for j in range(i * i, MX, i):
                    primes[j] = False
        cnts = [0] * MX
        last_prime = inf
        for i in range(MX - 2, 0, -1):
            if not primes[i]:
                cnts[i] = last_prime - i
            elif i == 2:
                last_prime = i
                cnts[i] = 2
            else:
                last_prime = i
                cnts[i] = 1
        res = 0
        for i, x in enumerate(nums):
            if (i & 1 == 0) == primes[x]:
                continue
            res += cnts[x]
        return res

    # 3897. 连接二进制片段得到的最大值 (Maximum Value of Concatenated Binary Segments)
    def maxValue(self, nums1: list[int], nums0: list[int]) -> int:
        MOD = 10**9 + 7
        MX = 2 * (10**5) + 1
        pow2 = [0] * MX
        pow2[0] = 1
        for i in range(1, MX):
            pow2[i] = pow2[i - 1] * 2 % MOD
        a = []
        for x, y in zip(nums1, nums0):
            a.append((x, y))
        a.sort(key=lambda o: (o[1] != 0, -o[0], o[1]))
        res = 0
        for x, y in a:
            res = ((1 + res) * pow2[x + y] % MOD - pow2[y]) % MOD
        return res

    # 3898. 统计每个顶点的度 (Find the Degree of Each Vertex)
    def findDegrees(self, matrix: list[list[int]]) -> list[int]:
        n = len(matrix)
        res = [0] * n
        for i in range(n):
            for j in range(n):
                res[i] += matrix[i][j]
        return res

    # 3899. 三角形的内角度数 (Angles of a Triangle) --余弦定理
    def internalAngles(self, sides: list[int]) -> list[float]:
        sides.sort()
        if sides[0] + sides[1] <= sides[2]:
            return []
        cos_a = (sides[1] ** 2 + sides[2] ** 2 - sides[0] ** 2) / (
            sides[1] * sides[2] * 2
        )
        cos_b = (sides[0] ** 2 + sides[2] ** 2 - sides[1] ** 2) / (
            sides[0] * sides[2] * 2
        )
        cos_c = (sides[0] ** 2 + sides[1] ** 2 - sides[2] ** 2) / (
            sides[0] * sides[1] * 2
        )
        return [
            math.degrees(math.acos(cos_a)),
            math.degrees(math.acos(cos_b)),
            math.degrees(math.acos(cos_c)),
        ]

    # 3900. 一次交换后的最长平衡子串 (Longest Balanced Substring After One Swap)
    def longestBalanced(self, s: str) -> int:
        res = 0
        n = len(s)
        cnt0 = s.count("0")
        cnt1 = n - cnt0
        d = defaultdict(list)
        d[0].append(-1)
        # 前缀和 1比0多的数量
        pre = 0
        for i, x in enumerate(s):
            pre += 1 if x == "1" else -1
            # 不交换
            if pre in d:
                res = max(res, i - d[pre][0])
            # 交换一次
            if pre - 2 in d:
                a = d[pre - 2]
                if (i - a[0] - 2) // 2 < cnt0:
                    res = max(res, i - a[0])
                elif len(a) >= 2:
                    res = max(res, i - a[1])

            if pre + 2 in d:
                a = d[pre + 2]
                if (i - a[0] - 2) // 2 < cnt1:
                    res = max(res, i - a[0])
                elif len(a) >= 2:
                    res = max(res, i - a[1])
            if len(d[pre]) < 2:
                d[pre].append(i)
        return res

    # 1848. 到目标元素的最小距离 (Minimum Distance to the Target Element)
    def getMinDistance(self, nums: List[int], target: int, start: int) -> int:
        i = j = start
        while i >= 0 or j < len(nums):
            if i >= 0:
                if target == nums[i]:
                    return start - i
                i -= 1
            if j < len(nums):
                if nums[j] == target:
                    return j - start
                j += 1

    # 2515. 到目标字符串的最短距离 (Shortest Distance to Target String in a Circular Array)
    def closestTarget(self, words: List[str], target: str, startIndex: int) -> int:
        a = [i for i, w in enumerate(words) if w == target]
        n = len(words)
        return (
            -1
            if len(a) == 0
            else min(min(n - abs(i - startIndex), abs(i - startIndex)) for i in a)
        )

    # 3488. 距离最小相等元素查询 (Closest Equal Element Queries)
    def solveQueries(self, nums: List[int], queries: List[int]) -> List[int]:
        d = defaultdict(list)
        n = len(nums)
        for i, x in enumerate(nums):
            d[x].append(i)
        a = [-1] * n
        for v in d.values():
            if len(v) <= 1:
                continue
            for i, p in enumerate(v):
                r1 = abs(v[i] - v[(i + 1) % len(v)])
                r2 = n - r1
                r3 = abs(v[i] - v[(i - 1) % len(v)])
                r4 = n - r3
                a[p] = min(r1, r2, r3, r4)
        return [a[q] for q in queries]

    # 1855. 下标对中的最大距离 (Maximum Distance Between a Pair of Values)
    def maxDistance(self, nums1: List[int], nums2: List[int]) -> int:
        m = len(nums1)
        res = 0
        i = 0
        for j, y in enumerate(nums2):
            while i < m and nums1[i] > y:
                i += 1
            if i == m:
                break
            res = max(res, j - i)
        return res

    # 3903. 最小稳定下标 I (Smallest Stable Index I)
    # 3904. 最小稳定下标 II (Smallest Stable Index II)
    def firstStableIndex(self, nums: list[int], k: int) -> int:
        n = len(nums)
        suf_min = [inf] * n
        suf_min[-1] = nums[-1]
        for i in range(n - 2, -1, -1):
            suf_min[i] = min(suf_min[i + 1], nums[i])
        pre_max = 0
        for i, x in enumerate(nums):
            pre_max = max(pre_max, x)
            if pre_max - suf_min[i] <= k:
                return i
        return -1

    # 3905. 多源洪水灌溉 (Multi Source Flood Fill)
    def colorGrid(self, n: int, m: int, sources: list[list[int]]) -> list[list[int]]:
        res = [[0] * m for _ in range(n)]
        sources.sort(key=lambda o: -o[-1])
        q = deque()
        for x, y, c in sources:
            res[x][y] = c
            q.append((x, y, c))

        while q:
            s = len(q)
            for _ in range(s):
                x, y, c = q.popleft()
                for dx, dy in (0, 1), (0, -1), (1, 0), (-1, 0):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < n and 0 <= ny < m and res[nx][ny] == 0:
                        res[nx][ny] = c
                        q.append((nx, ny, c))
        return res

    # 3906. 统计网格路径中好整数的数目 (Count Good Integers on a Grid Path)
    def countGoodIntegersOnPath(self, l: int, r: int, directions: str) -> int:
        def cal(x: int) -> int:
            @cache
            def dfs(i: int, j: int, is_limit: bool) -> int:
                if i == 16:
                    return 1
                res = 0
                up = int(s[i]) if is_limit else 9
                for d in range(j if in_path >> i & 1 else 0, up + 1):
                    res += dfs(
                        i + 1, d if in_path >> i & 1 else j, is_limit and up == d
                    )
                return res

            s = str(x).zfill(16)
            # dfs(i, j, is_limit) 当前第i位， 上一个数选的是j
            return dfs(0, 0, True)

        in_path = 1
        p = 0
        for d in directions:
            if d == "R":
                p += 1
            else:
                p += 4
            in_path |= 1 << p
        return cal(r) - cal(l - 1)

    # 1722. 执行交换操作后的最小汉明距离 (Minimize Hamming Distance After Swap Operations)
    def minimumHammingDistance(
        self, source: List[int], target: List[int], allowedSwaps: List[List[int]]
    ) -> int:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if r1 == r2:
                    return
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r1] += 1

        n = len(source)
        _union = union(n)
        for u, v in allowedSwaps:
            _union.union(u, v)
        g = defaultdict(list)
        for i in range(n):
            r = _union.get_root(i)
            g[r].append(i)
        res = 0
        for l in g.values():
            d = defaultdict(int)
            for i in l:
                d[source[i]] += 1
                d[target[i]] -= 1
            res += sum(abs(x) for x in d.values()) // 2
        return res

    # 1722. 执行交换操作后的最小汉明距离 (Minimize Hamming Distance After Swap Operations)
    def minimumHammingDistance(
        self, source: List[int], target: List[int], allowedSwaps: List[List[int]]
    ) -> int:
        def dfs(x: int):
            vis[x] = True
            diff[source[x]] += 1
            diff[target[x]] -= 1
            for y in g[x]:
                if not vis[y]:
                    dfs(y)

        n = len(source)
        g = [[] for _ in range(n)]
        for u, v in allowedSwaps:
            g[u].append(v)
            g[v].append(u)
        res = 0
        vis = [False] * n
        for i in range(n):
            if not vis[i]:
                diff = defaultdict(int)
                dfs(i)
                res += sum(abs(v) for v in diff.values())
        return res // 2

    # 2452. 距离字典两次编辑以内的单词 (Words Within Two Edits of Dictionary)
    def twoEditWords(self, queries: List[str], dictionary: List[str]) -> List[str]:
        res = []
        for q in queries:
            for d in dictionary:
                if sum(x != y for x, y in zip(q, d)) <= 2:
                    res.append(q)
                    break
        return res

    # 2615. 等值距离和 (Sum of Distances)
    def distance(self, nums: List[int]) -> List[int]:
        n = len(nums)
        res = [0] * n
        d = defaultdict(list)
        for i, x in enumerate(nums):
            d[x].append(i)
        for l in d.values():
            pre = [0] * len(l)
            for i in range(1, len(l)):
                pre[i] = pre[i - 1] + i * (l[i] - l[i - 1])
            res[l[-1]] = pre[-1]
            suf = 0
            for i in range(len(l) - 2, -1, -1):
                suf += (len(l) - i - 1) * (l[i + 1] - l[i])
                res[l[i]] = pre[i] + suf
        return res

    # 1559. 二维网格图中探测环 (Detect Cycles in 2D Grid)
    def containsCycle(self, grid: List[List[str]]) -> bool:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                if self.is_connected(p1, p2):
                    return
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        def cal(x: int, y: int) -> int:
            return x * n + y

        m, n = len(grid), len(grid[0])
        _u = union(m * n)
        for i in range(m):
            for j in range(n):
                if (
                    i
                    and j
                    and grid[i][j] == grid[i - 1][j] == grid[i][j - 1]
                    and _u.is_connected(cal(i - 1, j), cal(i, j - 1))
                ):
                    return True
                if i and grid[i - 1][j] == grid[i][j]:
                    _u.union(cal(i - 1, j), cal(i, j))
                if j and grid[i][j - 1] == grid[i][j]:
                    _u.union(cal(i, j - 1), cal(i, j))
        return False

    # 3908. 有效数字 (Valid Digit Number)
    def validDigit(self, n: int, x: int) -> bool:
        last = 0
        has_x = False
        while n:
            n, mod = divmod(n, 10)
            if mod == x:
                has_x = True
            last = mod
        return last != x and has_x

    # 3909. 比较双调部分的和 (Compare Sums of Bitonic Parts)
    def compareBitonicSums(self, nums: list[int]) -> int:
        mx = max(nums)
        s = sum(nums) + mx
        pre = 0
        for x in nums:
            pre += x
            if x == mx:
                if pre == s - pre:
                    return -1
                if pre > s - pre:
                    return 0
                return 1

    # 3910. 统计节点和为偶数的连通子图 (Count Connected Subgraphs with Even Node Sum)
    def evenSumSubgraphs(self, nums: list[int], edges: list[list[int]]) -> int:
        def dfs(x: int):
            nonlocal u
            u |= 1 << x
            if u == mask:
                return
            for y in g[x]:
                if mask >> y & 1 and u >> y & 1 == 0:
                    dfs(y)

        n = len(nums)
        g = [[] for _ in range(1 << n)]
        for u, v in edges:
            g[u].append(v)
            g[v].append(u)
        s = [0] * (1 << n)
        res = 0
        for mask in range(1, 1 << n):
            u = 0
            lb = (mask & -mask).bit_length() - 1
            s[mask] = (s[mask & (mask - 1)] + nums[lb]) % 2
            if s[mask] == 0:
                dfs(lb)
                if u == mask:
                    res += 1
        return res

    # 3912. 数组中的有效元素 (Valid Elements in an Array)
    def findValidElements(self, nums: list[int]) -> list[int]:
        n = len(nums)
        b = [False] * n
        b[0] = b[-1] = True
        mx = nums[0]
        for i in range(1, n):
            if nums[i] > mx:
                b[i] = True
            mx = max(mx, nums[i])
        mx = nums[-1]
        for i in range(n - 2, -1, -1):
            if nums[i] > mx:
                b[i] = True
                mx = nums[i]
        return [nums[i] for i, x in enumerate(b) if x]

    # 3913. 按频率对元音排序 (Sort Vowels by Frequency)
    def sortVowels(self, s: str) -> str:
        d = defaultdict(list)
        for i, x in enumerate(s):
            if x in "aeiou":
                if x not in d:
                    d[x] = [1, i]
                else:
                    cur = d[x]
                    cur[0] += 1
        a = []
        for k, v in d.items():
            a.append([k, v[0], v[1]])
        a.sort(key=lambda o: (-o[1], o[2]))
        j = 0
        res = []
        for x in s:
            if x not in "aeiou":
                res.append(x)
            else:
                res.append(a[j][0])
                a[j][1] -= 1
                if a[j][1] == 0:
                    j += 1
        return "".join(res)

    # 3914. 使数组非递减需要的最小累计值 (Minimum Operations to Make Array Non Decreasing)
    def minOperations(self, nums: list[int]) -> int:
        pre = 0
        res = 0
        for x in nums:
            x += res
            add = max(0, pre - x)
            res += add
            pre = x + add
        return res

    # 1391. 检查网格中是否存在有效路径 (Check if There is a Valid Path in a Grid)
    def hasValidPath(self, grid: List[List[int]]) -> bool:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                if self.is_connected(p1, p2):
                    return
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        def cal(x: int, y: int) -> int:
            return x * n + y

        m, n = len(grid), len(grid[0])
        u = union(m * n)
        for i in range(m):
            for j in range(n):
                if i:
                    if (grid[i][j] == 2 or grid[i][j] == 5 or grid[i][j] == 6) and (
                        grid[i - 1][j] == 2
                        or grid[i - 1][j] == 3
                        or grid[i - 1][j] == 4
                    ):
                        u.union(cal(i, j), cal(i - 1, j))
                if j:
                    if (grid[i][j] == 1 or grid[i][j] == 3 or grid[i][j] == 5) and (
                        grid[i][j - 1] == 1
                        or grid[i][j - 1] == 4
                        or grid[i][j - 1] == 6
                    ):
                        u.union(cal(i, j), cal(i, j - 1))
        return u.is_connected(cal(0, 0), cal(m - 1, n - 1))

    # 2033. 获取单值网格的最小操作数 (Minimum Operations to Make a Uni-Value Grid)
    def minOperations(self, grid: List[List[int]], x: int) -> int:
        m, n = len(grid), len(grid[0])
        mod = grid[0][0] % x
        a = []
        s = 0
        for i in range(m):
            for j in range(n):
                if grid[i][j] % x != mod:
                    return -1
                a.append(grid[i][j])
                s += grid[i][j]
        a.sort()
        res = inf
        pre_s = 0
        for i, v in enumerate(a):
            _a1 = (v * i - pre_s) // x
            pre_s += v
            _a2 = ((s - pre_s) - (len(a) - i - 1) * v) // x
            res = min(res, _a1 + _a2)
        return res

    # 396. 旋转函数 (Rotate Function)
    def maxRotateFunction(self, nums: list[int]) -> int:
        n = len(nums)
        f = sum(i * x for i, x in enumerate(nums))  # F(0)
        s = sum(nums)  # nums 的总和

        ans = f
        for i in range(n - 1, 0, -1):
            f += s - n * nums[i]
            ans = max(ans, f)
        return ans

    # 796. 旋转字符串 (Rotate String)
    def rotateString(self, s: str, goal: str) -> bool:
        return any(s[i:] + s[:i] == goal for i in range(len(s)))

    # 61. 旋转链表 (Rotate List)
    def rotateRight(self, head: Optional[ListNode], k: int) -> Optional[ListNode]:
        n = 0
        p = head
        while p:
            n += 1
            p = p.next
        if n == 0:
            return head
        k %= n
        fast = head
        while k:
            k -= 1
            fast = fast.next
        slow = head
        while fast.next:
            slow = slow.next
            fast = fast.next
        fast.next = head
        res = slow.next
        slow.next = None
        return res

    # 3917. 统计下标的相反奇偶性得分 (Count Indices With Opposite Parity)
    def countOppositeParity(self, nums: list[int]) -> list[int]:
        n = len(nums)
        cnts = [0] * 2
        for i in range(n - 1, -1, -1):
            x = nums[i] & 1
            nums[i] = cnts[x ^ 1]
            cnts[x] += 1
        return nums

    # 3918. 区间内的质数和 (Sum of Primes Between Number and Its Reverse)
    def sumOfPrimesInRange(self, n: int) -> int:
        MX = 1001
        prime = [True] * MX
        prime[1] = False
        for i in range(2, MX):
            if prime[i]:
                for j in range(i * i, MX, i):
                    prime[j] = False

        def rev(x: int) -> int:
            res = 0
            while x:
                res = res * 10 + x % 10
                x //= 10
            return res

        r = rev(n)
        return sum(i for i in range(min(r, n), max(r, n) + 1) if prime[i])

    # 3919. 在下标间移动的最小代价 (Minimum Cost to Move Between Indices)
    def minCost(self, nums: list[int], queries: list[list[int]]) -> list[int]:
        n = len(nums)
        sum_l = [0] * n  # sum_l[i] 等于从 i 移动到 0 的代价和
        sum_r = [0] * n  # sum_r[i] 等于从 0 移动到 i 的代价和
        for i in range(1, n):
            # 往左走 i -> i-1
            if (
                i < n - 1 and nums[i] - nums[i - 1] > nums[i + 1] - nums[i]
            ):  # closest(i) = i+1
                cost = nums[i] - nums[i - 1]  # 只能用方式一往左走
            else:
                cost = 1
            sum_l[i] = sum_l[i - 1] + cost

            # 往右走 i-1 -> i
            if (
                i > 1 and nums[i - 1] - nums[i - 2] <= nums[i] - nums[i - 1]
            ):  # closest(i-1) = i-2
                cost = nums[i] - nums[i - 1]  # 只能用方式一往右走
            else:
                cost = 1
            sum_r[i] = sum_r[i - 1] + cost

        ans = [0] * len(queries)
        for i, q in enumerate(queries):
            l, r = q
            if l < r:
                # cost(0 -> r) - cost(0 -> l) = cost(l -> r)
                ans[i] = sum_r[r] - sum_r[l]
            else:
                # cost(l -> 0) - cost(r -> 0) = cost(l -> r)
                ans[i] = sum_l[l] - sum_l[r]
        return ans

    # 1861. 旋转盒子 (Rotating the Box)
    def rotateTheBox(self, boxGrid: List[List[str]]) -> List[List[str]]:
        def check(a: List[str]) -> List[int]:
            res = [0] * len(a)
            cnt = 0
            for i, x in enumerate(a):
                if x == "*":
                    res[i] = -1
                    if cnt:
                        res[i - 1] = cnt
                        cnt = 0
                    continue
                if x == "#":
                    cnt += 1
                if i == len(a) - 1:
                    res[i] = cnt
            return res

        m, n = len(boxGrid), len(boxGrid[0])
        res = [[None] * m for _ in range(n)]
        for i in range(m - 1, -1, -1):
            r = check(boxGrid[i])
            cnt = 0
            for j in range(n - 1, -1, -1):
                if r[j] == -1:
                    res[j][m - i - 1] = "*"
                elif r[j] > 0:
                    cnt = r[j] - 1
                    res[j][m - i - 1] = "#"
                elif cnt:
                    cnt -= 1
                    res[j][m - i - 1] = "#"
                else:
                    res[j][m - i - 1] = "."
        return res

    # 1914. 循环轮转矩阵 (Cyclically Rotating a Grid)
    def rotateGrid(self, grid: List[List[int]], k: int) -> List[List[int]]:
        m, n = len(grid), len(grid[0])
        i0, i1, j0, j1 = 0, m - 1, 0, n - 1
        for _ in range(min(m, n) // 2):
            a = []
            i, j = i0, j0
            while j < j1:
                a.append(grid[i][j])
                j += 1
            while i < i1:
                a.append(grid[i][j])
                i += 1
            while j > j0:
                a.append(grid[i][j])
                j -= 1
            while i > i0:
                a.append(grid[i][j])
                i -= 1
            l = len(a)
            k0 = k % l
            a = a[k0:] + a[:k0]
            id = 0
            while j < j1:
                grid[i][j] = a[id]
                id += 1
                j += 1
            while i < i1:
                grid[i][j] = a[id]
                id += 1
                i += 1
            while j > j0:
                grid[i][j] = a[id]
                id += 1
                j -= 1
            while i > i0:
                grid[i][j] = a[id]
                id += 1
                i -= 1
            i0 += 1
            i1 -= 1
            j0 += 1
            j1 -= 1
        return grid

    # 2553. 分割数组中数字的数位 (Separate the Digits in an Array)
    def separateDigits(self, nums: List[int]) -> List[int]:
        res = []
        for x in nums:
            for d in str(x):
                res.append(int(d))
        return res

    # 3921. 分数验证器 (Score Validator)
    def scoreValidator(self, events: list[str]) -> list[int]:
        score, counter = 0, 0
        for x in events:
            if x.isdigit():
                score += int(x)
            elif x == "W":
                counter += 1
            else:
                score += 1
            if counter == 10:
                break
        return [score, counter]

    # 3922. 使二进制字符串连贯的最少翻转次数 (Minimum Flips to Make Binary String Coherent)
    def minFlips(self, s: str) -> int:
        n = len(s)
        cnt1 = s.count("1")
        # 都是1或都是0
        res = min(cnt1, n - cnt1)
        # 既有1也有0的情况，若首尾都是1，则吧中间的都变成0
        # 否则需要整个字符串只保留1个1
        return min(res, max(0, max(0, cnt1 - 1 - int(s[0] == s[-1] == "1"))))

    # 3925. 连接逆序数组 (Concatenate Array With Reverse)
    def concatWithReverse(self, nums: list[int]) -> list[int]:
        return nums + list(reversed(nums))

    # 3926. 有效单词计数 (Count Valid Word Occurrences)
    def countWordOccurrences(self, chunks: list[str], queries: list[str]) -> list[int]:
        s = "".join(chunks)
        cnt = defaultdict(int)

        for t in s.split():  # 不用 split 的写法见另一份代码
            n = len(t)
            i = 0
            while i < n:
                if t[i] == "-":
                    i += 1
                    continue
                start = i
                # 遇到 "--"（连续两个 '-'）就跳出循环
                while i < n and (t[i] != "-" or i < n - 1 and t[i + 1] != "-"):
                    i += 1
                cnt[t[start:i]] += 1

        return [cnt[q] for q in queries]

    # 3927. 可整除替换后的数组最小元素和 (Minimize Array Sum Using Divisible Replacements)
    def minArraySum(self, nums: list[int]) -> int:
        d = defaultdict(int)
        n = len(nums)
        for x in nums:
            if x == 1:
                return n
            d[x] += 1
        MX = 10**5 + 1
        prime = [True] * MX
        for i in range(2, MX):
            if prime[i]:
                for j in range(i * i, MX, i):
                    prime[j] = False
        res = 0
        for k, v in d.items():
            if prime[k]:
                res += k * v
            else:
                _min = inf
                for i in range(2, isqrt(k) + 1):
                    if k % i == 0:
                        if i in d:
                            res += i * v
                            break
                        if k // i in d:
                            _min = min(_min, k // i)
                else:
                    if _min < inf:
                        res += _min * v
                    else:
                        res += k * v
        return res

    # 1665. 完成所有任务的最少初始能量 (Minimum Initial Energy to Finish Tasks)
    def minimumEffort(self, tasks: List[List[int]]) -> int:
        tasks.sort(key=lambda o: o[1] - o[0])
        res = 0
        for actual, minimum in tasks:
            res = max(res + actual, minimum)
        return res

    # 3924. 有限重边的最小阈值路径 (Minimum Threshold Path With Limited Heavy Edges)
    def minimumThreshold(
        self, n: int, edges: List[List[int]], source: int, target: int, k: int
    ) -> int:
        def check(limit: int) -> bool:
            dis = [k + 1] * n
            dis[source] = 0
            q = []
            q.append((0, source))
            heapq.heapify(q)
            while q:
                c, x = heapq.heappop(q)
                if x == target:
                    return True
                if c > dis[x]:
                    continue
                for y, w in g[x]:
                    if c + (w > limit) < dis[y]:
                        dis[y] = c + (w > limit)
                        heapq.heappush(q, (c + (w > limit), y))
            return False

        if source == target:
            return 0
        g = [[] for _ in range(n)]
        mx = 0
        for u, v, w in edges:
            g[u].append((v, w))
            g[v].append((u, w))
            mx = max(mx, w)
        left = 0
        right = mx
        while left <= right:
            mid = left + ((right - left) >> 1)
            if check(mid):
                right = mid - 1
            else:
                left = mid + 1
        return -1 if right + 1 > mx else right + 1

    # 3923. 得到目标点的最少代数 (Minimum Generations to Target Point)
    def minGenerations(self, points: List[List[int]], target: List[int]) -> int:
        tar = tuple(target)
        cur = set(map(tuple, points))
        res = 0
        for res in count(0):
            if tar in cur:
                return res
            nxt = cur.copy()
            for (x0, y0, z0), (x1, y1, z1) in combinations(cur, 2):
                nxt.add((((x0 + x1) // 2), ((y0 + y1) // 2), ((z0 + z1) // 2)))
            if len(nxt) == len(cur):
                return -1
            cur = nxt

    # 3928. 购买苹果的最低成本 II (Minimum Cost to Buy Apples II)
    def minCost(self, n: int, prices: List[int], roads: List[List[int]]) -> List[int]:
        def cal(start: int, carry_apple: bool) -> List[int]:
            dis = [inf if carry_apple else prices[start]] * n
            dis[start] = 0
            q = []
            heapq.heapify(q)
            q.append((0, start))
            while q:
                d, x = heapq.heappop(q)
                if d > dis[x]:
                    continue
                for y, cost, tax in g[x]:
                    dx = cost * tax if carry_apple else cost
                    if d + dx < dis[y]:
                        dis[y] = d + dx
                        heapq.heappush(q, (d + dx, y))
            return dis

        g = [[] for _ in range(n)]
        for u, v, cost, tax in roads:
            g[u].append((v, cost, tax))
            g[v].append((u, cost, tax))
        # dis0[i][j] : 从i到j 不携带苹果，的最小值
        dis0 = [[inf] * n for _ in range(n)]
        # dis1[i][j] : 从i到j 携带苹果，的最小值
        dis1 = [[inf] * n for _ in range(n)]
        for i in range(n):
            # 从i出发，不携带苹果
            dis0[i] = cal(i, False)
            # 从i出发，携带苹果
            dis1[i] = cal(i, True)
        res = [inf] * n
        for i in range(n):
            for j in range(n):
                res[i] = min(res[i], dis0[i][j] + dis1[j][i] + prices[j])
        return res

    # 153. 寻找旋转排序数组中的最小值 (Find Minimum in Rotated Sorted Array)
    def findMin(self, nums: List[int]) -> int:
        n = len(nums)
        x = nums[-1]
        left = 0
        right = n - 2
        while left <= right:
            mid = left + ((right - left) >> 1)
            if nums[mid] < x:
                right = mid - 1
            else:
                left = mid + 1
        return nums[right + 1]

    # 154. 寻找旋转排序数组中的最小值 II (Find Minimum in Rotated Sorted Array II)
    def findMin(self, nums: List[int]) -> int:
        left, right = -1, len(nums) - 1  # 开区间 (-1, n-1)
        while left + 1 < right:  # 开区间不为空
            mid = (left + right) // 2
            if nums[mid] == nums[right]:
                right -= 1
            elif nums[mid] < nums[right]:
                right = mid
            else:
                left = mid
        return nums[right]

    # 1306. 跳跃游戏 III (Jump Game III)
    def canReach(self, arr: List[int], start: int) -> bool:
        n = len(arr)
        q = deque()
        q.append(start)
        vis = [False] * n
        vis[start] = True
        while q:
            x = q.popleft()
            if arr[x] == 0:
                return True
            if x - arr[x] >= 0 and not vis[x - arr[x]]:
                vis[x - arr[x]] = True
                q.append(x - arr[x])
            if x + arr[x] < n and not vis[x + arr[x]]:
                vis[x + arr[x]] = True
                q.append(x + arr[x])
        return False

    # 1345. 跳跃游戏 IV (Jump Game IV)
    def minJumps(self, arr: List[int]) -> int:
        n = len(arr)
        q = deque()
        d = defaultdict(list)
        for i, x in enumerate(arr):
            d[x].append(i)
        q.append((0, 0))
        vis = [False] * n
        vis[0] = True
        while q:
            pos, step = q.popleft()
            if pos == n - 1:
                return step
            for nxt in d[arr[pos]]:
                if not vis[nxt]:
                    vis[nxt] = True
                    q.append((nxt, step + 1))
            del d[arr[pos]]
            if pos - 1 >= 0 and not vis[pos - 1]:
                vis[pos - 1] = True
                q.append((pos - 1, step + 1))
            if not vis[pos + 1]:
                vis[pos + 1] = True
                q.append((pos + 1, step + 1))
        return -1

    # 3931. 检查相邻数字差 (Check Adjacent Digit Differences)
    def isAdjacentDiffAtMostTwo(self, s: str) -> bool:
        return all(abs(int(x) - int(y)) <= 2 for x, y in pairwise(s))

    # 3932. 统计区间内的完全 K 次幂数量 (Count K-th Roots in a Range)
    def countKthRoots(self, l: int, r: int, k: int) -> int:
        if k == 1:
            return r - l + 1
        res = 0
        for x in count(0):
            if pow(x, k) > r:
                break
            if l <= pow(x, k) <= r:
                res += 1
        return res

    # 3933. 矩阵中的局部最大值 II (Largest Local Values in a Matrix II)
    def countLocalMaximums(self, matrix: List[List[int]]) -> int:
        def check(x: int, a: List[List[int]]) -> int:
            pre = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(m):
                for j in range(n):
                    pre[i + 1][j + 1] = (
                        pre[i + 1][j]
                        + pre[i][j + 1]
                        - pre[i][j]
                        + int(matrix[i][j] > x)
                    )
            res = 0
            for i, j in a:
                x1, y1 = min(m, i + x + 1), min(n, j + x + 1)
                x0, y0 = max(0, i - x), max(0, j - x)
                cnt = pre[x1][y1] - pre[x1][y0] - pre[x0][y1] + pre[x0][y0]
                if i - x >= 0 and j - x >= 0:
                    cnt -= matrix[i - x][j - x] > x
                if i - x >= 0 and j + x < n:
                    cnt -= matrix[i - x][j + x] > x
                if i + x < m and j - x >= 0:
                    cnt -= matrix[i + x][j - x] > x
                if i + x < m and j + x < n:
                    cnt -= matrix[i + x][j + x] > x
                if cnt == 0:
                    res += 1
            return res

        m, n = len(matrix), len(matrix[0])
        d = defaultdict(list)
        for i in range(m):
            for j in range(n):
                if matrix[i][j]:
                    d[matrix[i][j]].append((i, j))
        return sum(check(k, v) for k, v in d.items())

    # 3934. 最短唯一子数组 (Smallest Unique Subarray) --滚动哈希
    def smallestUniqueSubarray(self, nums: List[int]) -> int:
        def has_unique_subarray(k: int):
            BASE = 131
            MOD = (1 << 61) - 1  # 梅森素数，碰撞率极低

            # 预计算 BASE^k mod MOD（用于滚出最左元素）
            power = pow(BASE, k, MOD)

            # 计算第一个窗口的哈希值
            h = 0
            for i in range(k):
                h = (h * BASE + nums[i]) % MOD

            count = {h: 1}

            # 滑动窗口，O(1) 滚动哈希
            for i in range(1, n - k + 1):
                # 滚出左边元素，滚入右边元素
                h = (h * BASE - nums[i - 1] * power + nums[i + k - 1]) % MOD
                count[h] = count.get(h, 0) + 1

            # 检查是否存在只出现一次的子数组
            return any(v == 1 for v in count.values())

        n = len(nums)
        left = 1
        right = n
        while left <= right:
            mid = left + ((right - left) >> 1)
            if has_unique_subarray(mid):
                right = mid - 1
            else:
                left = mid + 1
        return right + 1

    # 2540. 最小公共值 (Minimum Common Value)
    def getCommon(self, nums1: List[int], nums2: List[int]) -> int:
        j = 0
        for x in nums1:
            while j < len(nums2) and nums2[j] < x:
                j += 1
            if j == len(nums2):
                break
            if nums2[j] == x:
                return x
        return -1

    # 33. 搜索旋转排序数组 (Search in Rotated Sorted Array)
    def search(self, nums: List[int], target: int) -> int:
        n = len(nums)
        x = nums[-1]
        left = 0
        right = n - 2
        while left <= right:
            mid = left + ((right - left) >> 1)
            if nums[mid] < x:
                right = mid - 1
            else:
                left = mid + 1
        # 最小值对应的下标
        i = right + 1
        # target只可能在[0, i - 1] 中
        left, right = -1, -1
        if target > nums[-1]:
            left = 0
            right = i - 1
        # target只可能在[i, n - 1] 中
        else:
            left = i
            right = n - 1
        while left <= right:
            mid = left + ((right - left) >> 1)
            if nums[mid] == target:
                return mid
            if nums[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        return -1

    # 1752. 检查数组是否经排序和轮转得到 (Check if Array Is Sorted and Rotated)
    def check(self, nums: List[int]) -> bool:
        cnt = 0
        for x, y in pairwise(nums):
            if x > y:
                cnt += 1
                if cnt == 2:
                    return False
        return cnt == 0 or nums[-1] <= nums[0]

    # 3936. 将 0 移到末尾的最少交换次数 (Minimum Swaps to Move Zeros to End)
    def minimumSwaps(self, nums: list[int]) -> int:
        n = len(nums)
        left = 0
        right = n - 1
        res = 0
        while left < right:
            while left < right and nums[left]:
                left += 1
            while left < right and nums[right] == 0:
                right -= 1
            if left < right:
                left += 1
                right -= 1
                res += 1
        return res

    # 3937. 使数组变为模交替数组的最少操作次数 I (Minimum Operations to Make Array Modulo Alternating I)
    def minOperations(self, nums: list[int], k: int) -> int:
        def check(start: int) -> List[int]:
            s0, x0, s1 = inf, inf, inf
            for x in range(k):
                s = 0
                for i in range(start, len(nums), 2):
                    v = nums[i] % k
                    d = abs(v - x)
                    s += min(d, k - d)
                if s <= s0:
                    s1 = s0
                    s0 = s
                    x0 = x
                elif s <= s1:
                    s1 = s
            return [s0, x0, s1]

        s0, x0, s1 = check(0)
        s2, y0, s3 = check(1)
        if x0 != y0:
            return s0 + s2
        return min(s0 + s3, s1 + s2)

    # 3938. 矩阵中最大共享路径和 (Maximum Path Intersection Sum in a Grid)
    def maxScore(self, grid: List[List[int]]) -> int:
        def check(a: List[List[int]]) -> int:
            m, n = len(a), len(a[0])
            res = -inf
            for i in range(1, m - 1):
                for j in range(1, n - 1):
                    res = max(res, a[i][j])
            for row in a:
                s0, s1, pre = 0, 0, 0
                min_s1 = inf
                for x in row:
                    pre += x
                    res = max(res, pre - min_s1)
                    s1 = s0
                    s0 = pre
                    min_s1 = min(min_s1, s1)
            return res

        def rotate(grid: List[List[int]]) -> List[List[int]]:
            m, n = len(grid), len(grid[0])
            res = [[0] * m for _ in range(n)]
            for i in range(m):
                for j in range(n):
                    res[j][i] = grid[i][j]
            return res

        res0 = check(grid)
        r_grid = rotate(grid)
        res1 = check(r_grid)
        return max(res0, res1)

    # 3940. 限制有序数组中的元素出现次数 (Limit Occurrences in Sorted Array)
    def limitOccurrences(self, nums: list[int], k: int) -> list[int]:
        cnt = 0
        pre = -1
        res = []
        for x in nums:
            if x != pre:
                cnt = 0
                pre = x
            cnt += 1
            if cnt <= k:
                res.append(x)
        return res

    # 3941. 密码强度 (Password Strength)
    def passwordStrength(self, password: str) -> int:
        s = set(password)
        res = 0
        for c in s:
            if "a" <= c <= "z":
                res += 1
            elif "A" <= c <= "Z":
                res += 2
            elif "0" <= c <= "9":
                res += 3
            else:
                res += 5
        return res

    # 2126. 摧毁小行星 (Destroying Asteroids)
    def asteroidsDestroyed(self, mass: int, asteroids: List[int]) -> bool:
        asteroids.sort()
        for x in asteroids:
            if mass < x:
                return False
            mass += x
        return True

    # 2144. 打折购买糖果的最小开销 (Minimum Cost of Buying Candies With Discount)
    def minimumCost(self, cost: List[int]) -> int:
        cost.sort()
        res = sum(cost)
        for i in range(len(cost) - 3, -1, -3):
            res -= cost[i]
        return res

    # 3945. 计算数字频率得分 (Digit Frequency Score)
    def digitFrequencyScore(self, n: int) -> int:
        cnts = [0] * 10
        while n:
            n, m = divmod(n, 10)
            cnts[m] += 1
        return sum(i * c for i, c in enumerate(cnts))

    # 3946. 购买最多物品数目 I (Maximum Number of Items From Sale I)
    def maximumSaleItems(self, items: List[List[int]], budget: int) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i < 0:
                return 0
            # 不选i
            res = dfs(i - 1, j)
            # 选i
            if j >= items[i][1]:
                res = max(res, dfs(i - 1, j - items[i][1]) + 1 + cnts[i])
            return res

        cnts = [0] * len(items)
        min_price = inf
        for i, (fi, p) in enumerate(items):
            min_price = min(min_price, p)
            for j, (fj, _) in enumerate(items):
                if i != j:
                    if fj % fi == 0:
                        cnts[i] += 1
        res = 0
        for i in range(1, budget + 1):
            res = max(res, dfs(len(items) - 1, i) + (budget - i) // min_price)
        dfs.cache_clear()
        return res

    # 2574. 左右元素和的差值 (Left and Right Sum Differences)
    def leftRightDifference(self, nums: List[int]) -> List[int]:
        n = len(nums)
        suf = [0] * n
        s = 0
        for i in range(n - 1, -1, -1):
            suf[i] = s
            s += nums[i]
        res = [0] * n
        s = 0
        for i, x in enumerate(nums):
            res[i] = abs(s - suf[i])
            s += x
        return res

    # 2196. 根据描述创建二叉树 (Create Binary Tree From Descriptions)
    def createBinaryTree(self, descriptions: List[List[int]]) -> Optional[TreeNode]:
        nodes = defaultdict(TreeNode)
        root = 0

        for x, y, is_left in descriptions:
            if x not in nodes:
                nodes[x] = TreeNode(x)
                root ^= x
            if y not in nodes:
                nodes[y] = TreeNode(y)
                root ^= y
            if is_left:
                nodes[x].left = nodes[y]
            else:
                nodes[x].right = nodes[y]
            root ^= y

        return nodes[root]

    # 3950. 恰好一对连续置位 (Exactly One Consecutive Set Bits Pair)
    def consecutiveSetBits(self, n: int) -> bool:
        s = n & (n >> 1)
        return s.bit_count() == 1

    # 3951. 维持亮度的最小总能量 (Minimum Energy to Maintain Brightness)
    def minEnergy(self, n: int, brightness: int, intervals: list[list[int]]) -> int:
        intervals.sort()
        i = 0
        cnts = 0
        while i < len(intervals):
            right = intervals[i][1]
            left = intervals[i][0]
            j = i + 1
            while j < len(intervals) and intervals[j][0] <= right:
                right = max(right, intervals[j][1])
                j += 1
            cnts += right - left + 1
            i = j
        return cnts * ((brightness + 3 - 1) // 3)

    # 3952. 下标覆盖处的最大总和 (Maximum Total Value of Covered Indices)
    def maxTotal(self, nums: List[int], s: str) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i < 0:
                return 0
            if not pre[i + 1] and j:
                return -inf
            if s[i] == "0":
                return dfs(i - 1, 0) + (nums[i] if j else 0)
            if j == 0:
                return max(dfs(i - 1, 0) + nums[i], dfs(i - 1, 1))
            if pre[i + 1]:
                return dfs(i - 1, 1) + nums[i]
            return -inf

        n = len(s)
        pre = [False] * (n + 1)
        for i in range(n):
            pre[i + 1] = pre[i] or (s[i] == "0")
        return dfs(n - 1, 0)

    # 3954. 区间内的兼容数字之和 I (Sum of Compatible Numbers in Range I)
    def sumOfGoodIntegers(self, n: int, k: int) -> int:
        res = 0
        for x in range(max(1, n - k), n + k + 1):
            if x & n == 0:
                res += x
        return res

    # 3955. 成本限制的有效二进制字符串 (Valid Binary Strings With Cost Limit)
    def generateValidStrings(self, n: int, k: int) -> list[str]:
        def dfs(s: int):
            if len(path) == n:
                res.append("".join(path))
                return
            path.append("0")
            dfs(s)
            path.pop()
            if (len(path) == 0 or path[-1] == "0") and s + len(path) <= k:
                ns = s + len(path)
                path.append("1")
                dfs(ns)
                path.pop()

        path = []
        res = []
        dfs(0)
        return res

    # 2161. 根据给定数字划分数组 (Partition Array According to Given Pivot)
    def pivotArray(self, nums: List[int], pivot: int) -> List[int]:
        left = []
        right = []
        cnt = 0
        for x in nums:
            if x < pivot:
                left.append(x)
            elif x > pivot:
                right.append(x)
            else:
                cnt += 1
        return left + [pivot] * cnt + right

    # 2130. 链表最大孪生和 (Maximum Twin Sum of a Linked List)
    def pairSum(self, head: Optional[ListNode]) -> int:
        # 快慢指针
        fast = slow = head
        while fast:
            slow = slow.next
            fast = fast.next.next
        # 反转 slow
        pre = None
        cur = slow
        while cur:
            nxt = cur.next
            cur.next = pre
            pre = cur
            cur = nxt
        res = 0
        while pre:
            res = max(res, pre.val + head.val)
            pre = pre.next
            head = head.next
        return res

    # 3959. 判定好整数 (Check Good Integer)
    def checkGoodInteger(self, n: int) -> bool:
        squareSum = digitSum = 0
        while n:
            n, m = divmod(n, 10)
            squareSum += m * m
            digitSum += m
        return squareSum - digitSum >= 50

    # 3960. 频率平衡子数组 (Frequency Balance Subarray)
    def getLength(self, nums: List[int]) -> int:
        n = len(nums)
        res = 0
        d = defaultdict(int)
        cnts = defaultdict(int)
        for i in range(n):
            d.clear()
            cnts.clear()
            for j in range(i, n):
                c = d[nums[j]]
                if c:
                    cnts[c] -= 1
                    if cnts[c] == 0:
                        del cnts[c]
                d[nums[j]] += 1
                cnts[c + 1] += 1
                if len(d) == 1:
                    res = max(res, j - i + 1)
                elif len(cnts) == 2:
                    a = list(cnts.keys())
                    if a[0] * 2 == a[1] or a[1] * 2 == a[0]:
                        res = max(res, j - i + 1)
        return res

    # 3961. 设备评分的最大和 (Maximize Sum of Device Ratings)
    def maxRatings(self, units: List[List[int]]) -> int:
        if len(units[0]) == 1:
            return sum(unit[0] for unit in units)
        res = 0
        mn = mn2 = inf
        for unit in units:
            unit_min = unit_min2 = inf
            for x in unit:
                if x <= unit_min:
                    unit_min2 = unit_min
                    unit_min = x
                elif x <= unit_min2:
                    unit_min2 = x
            res += unit_min2
            mn2 = min(mn2, unit_min2)
            mn = min(mn, unit_min)
        res += mn - mn2
        return res

    # 2095. 删除链表的中间节点 (Delete the Middle Node of a Linked List)
    def deleteMiddle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        dummy = slow = fast = ListNode(0, head)
        while fast and fast.next and fast.next.next:
            slow = slow.next
            fast = fast.next.next
        slow.next = slow.next.next
        return dummy.next

    # 1344. 时钟指针的夹角 (Angle Between Hands of a Clock)
    def angleClock(self, hour: int, minutes: int) -> float:
        x = hour * 5 + 5 * minutes / 60
        y = minutes
        _abs = abs(x - y)
        _min = min(_abs, 60 - _abs)
        return _min * 6

    # 1732. 找到最高海拔 (Find the Highest Altitude)
    def largestAltitude(self, gain: List[int]) -> int:
        gain.insert(0, 0)
        return max(accumulate(gain))

    # 3963. 构造恰好一条路径的网格 (Create Grid With Exactly One Path)
    def createGrid(self, m: int, n: int) -> list[str]:
        res = [["#"] * n for _ in range(m)]
        for j in range(n):
            res[0][j] = "."
        for i in range(m):
            res[i][-1] = "."
        return ["".join(r) for r in res]

    # 3964. 照亮道路的最少灯泡数 (Minimum Lights to Illuminate a Road)
    def minLights(self, lights: list[int]) -> int:
        n = len(lights)
        diff = [0] * (n + 1)
        for i, x in enumerate(lights):
            if x:
                diff[max(0, i - x)] += 1
                diff[min(n, i + x + 1)] -= 1
        res = 0
        s = 0
        cur = 0
        for d in diff[:-1]:
            s += d
            if s == 0:
                cur += 1
            else:
                res += (cur + 2) // 3
                cur = 0
        res += (cur + 2) // 3
        return res

    # 3966. 统计范围内的好整数 (Count Good Integers in a Range)
    def goodIntegers(self, l: int, r: int, k: int) -> int:
        def cal(x: int) -> int:
            @cache
            def dfs(i: int, j: int, is_limit: bool, is_num: bool) -> int:
                if i == n:
                    return int(is_num)
                res = 0
                if not is_num:
                    res = dfs(i + 1, j, False, False)
                up = int(s[i]) if is_limit else 9
                for d in range(0 if is_num else 1, up + 1):
                    if not is_num or abs(d - j) <= k:
                        res += dfs(i + 1, d, is_limit and up == d, True)
                return res

            s = str(x)
            n = len(s)
            return dfs(0, 0, True, False)

        return cal(r) - cal(l - 1)

    # 3965. 任务完成时间 I (Finish Time of Tasks I)
    def finishTime(self, n: int, edges: List[List[int]], baseTime: List[int]) -> int:
        def dfs(x: int) -> int:
            latest, earliest = -inf, inf
            for y in g[x]:
                t = dfs(y)
                latest = max(latest, t)
                earliest = min(earliest, t)
            return max(0, latest - earliest + latest) + baseTime[x]

        g = [[] for _ in range(n)]
        for u, v in edges:
            g[u].append(v)
        return dfs(0)

    # 1189. “气球” 的最大数量 (Maximum Number of Balloons)
    def maxNumberOfBalloons(self, text: str) -> int:
        b, a, l, o, n = 0, 0, 0, 0, 0
        for x in text:
            if x == "b":
                b += 1
            elif x == "a":
                a += 1
            elif x == "l":
                l += 1
            elif x == "o":
                o += 1
            elif x == "n":
                n += 1
        return min(b, a, l // 2, o // 2, n)

    # 3968. 移动后的最大曼哈顿距离 (Maximum Manhattan Distance After All Moves)
    def maxDistance(self, moves: str) -> int:
        _dic = defaultdict(tuple)
        _dic["L"] = (-1, 0)
        _dic["R"] = (1, 0)
        _dic["U"] = (0, 1)
        _dic["D"] = (0, -1)
        cnt = 0
        x = 0
        y = 0
        for m in moves:
            if m == "_":
                cnt += 1
            else:
                dx, dy = _dic[m]
                x += dx
                y += dy
        return abs(x) + abs(y) + cnt

    # 3969. 求和后首尾数字相同的有效子数组 I (Valid Subarrays With Matching Sum Digits I)
    def countValidSubarrays(self, nums: list[int], x: int) -> int:
        n = len(nums)
        res = 0
        for i in range(n):
            s = 0
            for j in range(i, n):
                s += nums[j]
                if s % 10 == x == int(str(s)[0]):
                    res += 1
        return res

    # 3970. 最多 K 个连续相同字符的最短路径 (Shortest Path With At Most K Consecutive Identical Characters)
    def shortestPath(self, n: int, edges: List[List[int]], labels: str, k: int) -> int:
        g = [[] for _ in range(n)]
        for u, v, w in edges:
            g[u].append((v, w))
        dis = defaultdict(lambda: inf)
        # (x, k)
        dis[(0, 1)] = 0
        # d, k, x
        q = [(0, 1, 0)]
        heapq.heapify(q)
        while q:
            d, _k, x = heapq.heappop(q)
            if x == n - 1:
                return d
            for y, w in g[x]:
                if labels[x] != labels[y]:
                    if d + w < dis[(y, 1)]:
                        dis[(y, 1)] = d + w
                        heapq.heappush(q, (d + w, 1, y))
                elif _k + 1 <= k and d + w < dis[(y, _k + 1)]:
                    dis[(y, _k + 1)] = d + w
                    heapq.heappush(q, (d + w, _k + 1, y))
        return -1

    # 1846. 减小和重新排列数组后的最大元素 (Maximum Element After Decreasing and Rearranging)
    def maximumElementAfterDecrementingAndRearranging(self, arr: List[int]) -> int:
        arr.sort()
        res = val = 0
        for x in arr:
            val = min(x, val + 1)
            res = max(res, val)
        return res

    # 3974. K 个元素的最大总和 (Maximum Total Sum of K Selected Elements)
    def maxSum(self, nums: list[int], k: int, mul: int) -> int:
        nums.sort(reverse=True)
        res = 0
        for x in nums[:k]:
            res += x * max(1, mul)
            mul -= 1
        return res

    # 3975. 筛选忙碌区间 (Filter Occupied Intervals)
    def filterOccupiedIntervals(
        self, occupiedIntervals: List[List[int]], freeStart: int, freeEnd: int
    ) -> List[List[int]]:
        occupiedIntervals.sort()
        a = []
        n = len(occupiedIntervals)
        i = 0
        while i < n:
            l, r = occupiedIntervals[i]
            j = i
            while j < n and occupiedIntervals[j][0] - 1 <= r:
                r = max(r, occupiedIntervals[j][1])
                j += 1
            if freeStart > r or freeEnd < l:
                a.append((l, r))
            else:
                if l <= freeStart - 1:
                    a.append((l, freeStart - 1))
                if freeEnd + 1 <= r:
                    a.append((freeEnd + 1, r))
            i = j
        return a

    # 3977. 有限电量到达目标节点的最少时间 (Minimum Time to Reach Target With Limited Power)
    def minTimeMaxPower(
        self,
        n: int,
        edges: List[List[int]],
        power: int,
        cost: List[int],
        source: int,
        target: int,
    ) -> List[int]:
        dis_t = defaultdict(lambda: inf)
        dis_t[(source, power)] = 0
        g = [[] for _ in range(n)]
        for u, v, t in edges:
            g[u].append((v, t))
        # t, p, x
        q = [(0, -power, source)]
        heapq.heapify(q)
        while q:
            t, p, x = heapq.heappop(q)
            if x == target:
                return (t, -p)
            if -p >= cost[x]:
                for y, dt in g[x]:
                    if t + dt < dis_t[(y, -p - cost[x])]:
                        dis_t[(y, -p - cost[x])] = t + dt
                        heapq.heappush(q, (t + dt, p + cost[x], y))
        return (-1, -1)

    # 1967. 作为子字符串出现在单词中的字符串数目 (Number of Strings That Appear as Substrings in Word)
    def numOfStrings(self, patterns: List[str], word: str) -> int:
        return sum(x in word for x in patterns)

    # 2492. 两个城市间路径的最小分数 (Minimum Score of a Path Between Two Cities)
    def minScore(self, n: int, roads: List[List[int]]) -> int:
        def dfs(x: int) -> int:
            res = inf
            if vis[x]:
                return res
            vis[x] = True
            for y, d in g[x]:
                res = min(res, d, dfs(y))
            return res

        g = [[] for _ in range(n)]
        for u, v, d in roads:
            g[u - 1].append((v - 1, d))
            g[v - 1].append((u - 1, d))
        vis = [False] * n
        return dfs(0)

    # 2492. 两个城市间路径的最小分数 (Minimum Score of a Path Between Two Cities)
    def minScore(self, n: int, roads: List[List[int]]) -> int:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                if self.is_connected(p1, p2):
                    return
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        _u = union(n + 1)
        for u, v, _ in roads:
            _u.union(u, v)
        return min(d for u, _, d in roads if _u.is_connected(u, 1))

    # 2492. 两个城市间路径的最小分数 (Minimum Score of a Path Between Two Cities)
    def minScore(self, n: int, roads: List[List[int]]) -> int:
        g = [[] for _ in range(n)]
        for u, v, d in roads:
            g[u - 1].append((v - 1, d))
            g[v - 1].append((u - 1, d))
        q = deque()
        q.append(0)
        res = inf
        vis = [False] * n
        while q:
            x = q.popleft()
            if vis[x]:
                continue
            vis[x] = True
            for y, d in g[x]:
                res = min(res, d)
                q.append(y)
        return res

    # 3978. 唯一中间元素 (Unique Middle Element)
    def isMiddleElementUnique(self, nums: list[int]) -> bool:
        n = len(nums)
        x = nums[n // 2]
        return all(v != x for i, v in enumerate(nums) if i != n // 2)

    # 3979. 最大有效数对和 (Maximum Valid Pair Sum)
    def maxValidPairSum(self, nums: list[int], k: int) -> int:
        pre = -inf
        res = 0
        for i in range(k - 1, len(nums)):
            res = max(res, nums[i] + pre)
            pre = max(pre, nums[i - k + 1])
        return res

    # 3980. 变换二进制字符串的最少操作次数 (Minimum Operations to Transform Binary String)
    def minOperations(self, s1: str, s2: str) -> int:
        @cache
        def dfs(i: int) -> int:
            if i == n:
                return 0
            res = inf
            if s1[i] == s2[i]:
                res = min(res, dfs(i + 1))
                if i < n - 1 and s1[i + 1] == "1" and s2[i + 1] == "0":
                    res = min(res, dfs(i + 2) + 2)
            else:
                if s1[i] == "0":
                    res = min(res, dfs(i + 1) + 1)
                    if i < n - 1 and s1[i + 1] == "1" and s2[i + 1] == "0":
                        res = min(res, dfs(i + 2) + 3)
                else:
                    if i < n - 1:
                        # 11 -> 00
                        if s1[i + 1] == "1" and s2[i + 1] == "0":
                            res = min(res, dfs(i + 2) + 1)
                            # 111 -> 000
                            if i < n - 2 and s1[i + 2] == "1" and s2[i + 2] == "0":
                                res = min(res, dfs(i + 3) + 3)
                        # 10 -> 01
                        elif s1[i + 1] == "0" and s2[i + 1] == "1":
                            res = min(res, dfs(i + 2) + 3)
                            # 101 -> 010
                            if i < n - 2 and s1[i + 2] == "1" and s2[i + 2] == "0":
                                res = min(res, dfs(i + 3) + 5)
                        # 10 -> 00
                        # 11 -> 01
                        else:
                            res = min(res, dfs(i + 2) + 2)
                            # 101 -> 000
                            # 111 -> 010
                            if i < n - 2 and s1[i + 2] == "1" and s2[i + 2] == "0":
                                res = min(res, dfs(i + 3) + 4)

            return res

        n = len(s1)
        res = dfs(0)
        return res if res < inf else -1

    # 3982. 最大数字范围的整数之和 (Sum of Integers with Maximum Digit Range)
    def maxDigitRange(self, nums: list[int]) -> int:
        diff = res = 0
        for x in nums:
            v = x
            mx = 0
            mn = 9
            while v:
                v, m = divmod(v, 10)
                mx = max(mx, m)
                mn = min(mn, m)
            if mx - mn > diff:
                diff = mx - mn
                res = x
            elif mx - mn == diff:
                res += x
        return res

    # 3983. 一次替换后的子序列 (Subsequence After One Replacement)
    def canMakeSubsequence(self, s: str, t: str) -> bool:
        m, n = len(s), len(t)
        if m > n:
            return False
        if m == 1:
            return True
        left = [inf] * m
        i = 0
        for j, x in enumerate(t):
            if i < m and s[i] == x:
                left[i] = j
                i += 1
        right = [-inf] * m
        i = m - 1
        for j in range(n - 1, -1, -1):
            if i >= 0 and s[i] == t[j]:
                right[i] = j
                i -= 1
        for i in range(1, m - 1):
            if left[i - 1] + 1 < right[i + 1]:
                return True
        return right[1] > 0 or left[-2] < n - 1

    # 3984. 可整除游戏 (Divisible Game)
    def divisibleGame(self, nums: list[int]) -> int:
        if all(x == 1 for x in nums):
            return 10**9 + 5
        # ------------------------------- 将此处代码段写在class外部可通过
        MX = 10**6 + 1
        prime = [[] for _ in range(MX)]
        for i in range(2, MX):
            if not prime[i]:
                for j in range(i, MX, i):
                    prime[j].append(i)
        # -------------------------------
        all_primes = set()
        for x in nums:
            all_primes.update(prime[x])
        diff = -inf
        k = 0
        for p in sorted(all_primes):
            if p > mx:
                break
            pre = 0
            s = 0
            mx = -inf
            for x in nums:
                s += x if x % p == 0 else -x
                mx = max(mx, s - pre)
                pre = min(pre, s)
            if mx > diff:
                k = p
                diff = mx
        MOD = 10**9 + 7
        return diff * k % MOD

    # 2685. 统计完全连通分量的数量 (Count the Number of Complete Components)
    def countCompleteComponents(self, n: int, edges: List[List[int]]) -> int:

        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                if self.is_connected(p1, p2):
                    return
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        _d = defaultdict(set)
        _c = defaultdict(int)
        _s = set()
        _u = union(n)
        for u, v in edges:
            _u.union(u, v)
            _s.add(u)
            _s.add(v)
        for u, v in edges:
            r = _u.get_root(u)
            _d[r].add(u)
            _d[r].add(v)
            _c[r] += 1
        res = n - len(_s)
        for k, v in _d.items():
            if _c[k] == len(v) * (len(v) - 1) // 2:
                res += 1
        return res

    # 1331. 数组序号转换 (Rank Transform of an Array)
    def arrayRankTransform(self, arr: List[int]) -> List[int]:
        a = []
        for i, x in enumerate(arr):
            a.append((x, i))
        a.sort()
        res = [0] * len(arr)
        val = 0
        pre = -inf
        for x, i in a:
            if x != pre:
                pre = x
                val += 1
            res[i] = val
        return res

    # 3986. 统计起止时间经过的秒数 (Number of Elapsed Seconds Between Two Times)
    def secondsBetweenTimes(self, startTime: str, endTime: str) -> int:
        def cal(s: str) -> int:
            return int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[-2:])

        return cal(endTime) - cal(startTime)

    # 3987. 处理所有元素的成本 (Minimum Total Cost to Process All Elements)
    def minimumCost(self, nums: list[int], k: int) -> int:
        c = 0
        s = k
        for x in nums:
            d = max(0, x - s)
            cur_c = (d + k - 1) // k
            s += k * cur_c - x
            c += cur_c
        MOD = 10**9 + 7
        return (1 + c) * c // 2 % MOD

    # 3988. 创建一个恰好有 K 条路径的网格图 I (Create Grid With Exactly K Paths I)
    def createGrid(self, m: int, n: int, k: int) -> list[str]:
        f = [[0] * n for _ in range(m)]
        f[0][0] = 1
        for i in range(m):
            for j in range(n):
                if i - 1 >= 0 and j - 1 >= 0:
                    f[i][j] = f[i - 1][j] + f[i][j - 1]
                elif i - 1 >= 0:
                    f[i][j] = f[i - 1][j]
                elif j - 1 >= 0:
                    f[i][j] = f[i][j - 1]
        if f[-1][-1] < k:
            return []
        rev = False
        if m > n:
            rev = True
            m, n = n, m
        res = [["#"] * n for _ in range(m)]
        for j in range(n):
            res[0][j] = "."
        for i in range(m):
            res[i][-1] = "."
        if k == 2:
            res[1][-2] = "."
        if k == 3:
            res[1][-2] = res[1][-3] = "."
        if k == 4:
            if n >= 4:
                res[1][-2] = res[1][-3] = res[1][-4] = "."
            else:
                return ["..#", "...", "#.."]
        if rev:
            # 反转
            rev_res = [["#"] * m for _ in range(n)]
            for i in range(n):
                for j in range(m):
                    rev_res[i][j] = res[j][i]
            res = rev_res
        return ["".join(r) for r in res]

    # 3989. 网格中保持一致的最大列数 (Maximum Consistent Columns in a Grid)
    def maxConsistentColumns(self, grid: List[List[int]], limit: int) -> int:
        n = len(grid[0])
        f = [0] * n
        for i in range(n):
            mx = 0
            for j in range(i - 1, -1, -1):
                if f[j] > mx and all(abs(r[i] - r[j]) <= limit for r in grid):
                    mx = f[j]
            f[i] = mx + 1
        return max(f)

    # 3989. 网格中保持一致的最大列数 (Maximum Consistent Columns in a Grid)
    def maxConsistentColumns(self, grid: List[List[int]], limit: int) -> int:
        @cache
        def dfs(i: int) -> int:
            mx = 0
            for j in range(i - 1, -1, -1):
                if dfs(j) > mx and all(abs(r[i] - r[j]) <= limit for r in grid):
                    mx = dfs(j)
            return mx + 1

        n = len(grid[0])
        return max(dfs(i) for i in range(n))

    # 1291. 顺次数 (Sequential Digits)
    def sequentialDigits(self, low: int, high: int) -> List[int]:
        res = []
        l = len(str(low))
        for _l in range(l, 10):
            val = 0
            _add = 0
            for i in range(_l):
                val = val * 10 + (i + 1)
                _add = _add * 10 + 1

            for _ in range(10 - _l):
                if val > high:
                    return res
                if val >= low:
                    res.append(val)
                val += _add
        return res

    # 316. 去除重复字母 (Remove Duplicate Letters)
    # 1081. 不同字符的最小子序列 (Smallest Subsequence of Distinct Characters)
    def smallestSubsequence(self, s: str) -> str:
        pos = [deque() for _ in range(26)]
        k = 0
        for i, x in enumerate(s):
            id = ord(x) - ord("a")
            if len(pos[id]) == 0:
                k += 1
            pos[id].append(i)
        res = []
        while len(res) != k:
            for i, x in enumerate(pos):
                if len(x) == 0:
                    continue
                for y in pos:
                    if len(y) == 0:
                        continue
                    if y[-1] < x[0]:
                        break
                else:
                    res.append(chr(ord("a") + i))
                    p = x[0]
                    pos[i].clear()
                    for z in pos:
                        if len(z) == 0:
                            continue
                        while z and z[0] < p:
                            z.popleft()
                    break
        return "".join(res)

    # 3992. 重新排列字符串以避免字符对 (Rearrange String to Avoid Character Pair)
    def rearrangeString(self, s: str, x: str, y: str) -> str:
        a = [x for x in s]
        return "".join(sorted(a, reverse=y > x))

    # 3993. 交替数列的最大元素 (Maximum Value of an Alternating Sequence)
    def maximumValue(self, n: int, s: int, m: int) -> int:
        if n & 1:
            n -= 1
        return s + m * n // 2 - (max(0, n - 1)) // 2

    # 3996. 偶数次骑士移动 (Even Number of Knight Moves)
    def canReach(self, start: list[int], target: list[int]) -> bool:
        x, y = start[0], start[1]
        tx, ty = target[0], target[1]
        return (abs(x - tx) + abs(y - ty)) % 2 == 0

    # 3997. 统计二叉树中支配节点的数量 (Count Dominant Nodes in a Binary Tree)
    def countDominantNodes(self, root: TreeNode | None) -> int:
        def dfs(node: TreeNode | None) -> int:
            if node is None:
                return 0
            left = dfs(node.left)
            right = dfs(node.right)
            mx = max(left, right, node.val)
            if mx == node.val:
                nonlocal res
                res += 1
            return mx

        res = 0
        dfs(root)
        return res

    # 1260. 二维网格迁移 (Shift 2D Grid)
    def shiftGrid(self, grid: List[List[int]], k: int) -> List[List[int]]:
        m, n = len(grid), len(grid[0])
        k %= m * n
        res = [[0] * n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                p = (i * n + j + k) % (m * n)
                x = p // n
                y = p % n
                res[x][y] = grid[i][j]
        return res

    # 3995. 转换字符串的最小成本 III (Minimum Cost to Convert String III)
    def minCost(
        self, source: str, target: str, rules: list[list[str]], costs: list[int]
    ) -> int:
        @cache
        def dfs(i: int) -> int:
            def is_pattern(s: str, t: str) -> bool:
                return all(x == "*" or x == y for x, y in zip(s, t))

            if i == n:
                return 0
            res = inf
            if source[i] == target[i]:
                res = min(res, dfs(i + 1))
            for key in d.keys():
                if i + len(key) - 1 < n and is_pattern(key, source[i : i + len(key)]):
                    for r, c in d[key]:
                        if r == target[i : i + len(key)]:
                            res = min(res, dfs(i + len(key)) + c)
            return res

        d = defaultdict(list)
        for (pattern, replacemnt), cost in zip(rules, costs):
            cnt = pattern.count("*")
            d[pattern].append((replacemnt, cost + cnt))
        n = len(source)
        res = dfs(0)
        return res if res < inf else -1

    # 3994. 划分数组的最少相邻交换次数 (Minimum Adjacent Swaps to Partition Array)
    def minAdjacentSwaps(self, nums: list[int], a: int, b: int) -> int:
        ans = cnt1 = cnt2 = 0
        for x in nums:
            if x < a:  # x 视作 0
                ans += cnt1 + cnt2
            elif x <= b:  # x 视作 1
                ans += cnt2
                cnt1 += 1
            else:  # x 视作 2
                cnt2 += 1
        return ans % 1_000_000_007

    # 4000. 给定数位和的最大整数 (Largest Integer With Given Digit Sum)
    def largestInteger(self, n: int, s: int) -> int:
        if n * 9 < s:
            return -1
        res = 0
        while s or n:
            d = min(9, s)
            res = res * 10 + d
            s -= d
            n -= 1
        return res

    # 4001. 聚合两个时间序列 (Aggregate Two Time Series)
    def aggregateTimeSeries(
        self, series1: list[list[int]], series2: list[list[int]]
    ) -> list[list[int]]:
        m, n = len(series1), len(series2)
        i, j = 0, 0
        res = []
        while i < m and j < n:
            s = series1[i][1] + series2[j][1]
            if series1[i][0] < series2[j][0]:
                res.append((series1[i][0], s))
                i += 1
            elif series1[i][0] > series2[j][0]:
                res.append((series2[j][0], s))
                j += 1
            else:
                res.append((series1[i][0], s))
                i += 1
                j += 1
        if i < m:
            res.extend(series1[i:])
        if j < n:
            res.extend(series2[j:])
        return res

    # 4003. 交替方向的最小路径代价 III (Minimum Cost Path with Alternating Directions III)
    def minCost(self, m: int, n: int, penalty: List[List[int]]) -> int:
        dis = [[[inf] * 2 for _ in range(n)] for _ in range(m)]
        dis[0][0][0] = 1
        # d, x, y, odd_type
        q = []
        q.append((1, 0, 0, 0))
        heapq.heapify(q)
        dirs = (0, -1), (1, 0), (-1, 0), (0, 1)
        while q:
            d, x, y, odd_type = heapq.heappop(q)
            if x == m - 1 and y == n - 1:
                return d
            if d > dis[x][y][odd_type]:
                continue
            nxt_type = odd_type ^ 1
            # 原地不动
            if d + penalty[x][y] < dis[x][y][nxt_type]:
                dis[x][y][nxt_type] = d + penalty[x][y]
                heapq.heappush(q, (d + penalty[x][y], x, y, nxt_type))
            for i, (dx, dy) in enumerate(dirs):
                nx, ny = x + dx, y + dy
                if 0 <= nx < m and 0 <= ny < n:
                    nd = (
                        d
                        + (nx + 1) * (ny + 1)
                        + (penalty[x][y] if i & 1 != nxt_type else 0)
                    )
                    if nd < dis[nx][ny][nxt_type]:
                        dis[nx][ny][nxt_type] = nd
                        heapq.heappush(q, (nd, nx, ny, nxt_type))

    # 877. 石子游戏 (Stone Game)
    def stoneGame(self, piles: List[int]) -> bool:
        @cache
        def dfs(i: int, j: int, k: bool) -> int:
            if i > j:
                return 0
            if k:
                return max(
                    dfs(i + 1, j, not k) + piles[i], dfs(i, j - 1, not k) + piles[j]
                )
            return min(dfs(i + 1, j, not k) - piles[i], dfs(i, j - 1, not k) - piles[j])

        n = len(piles)
        return dfs(0, n - 1, True) > 0

    # 4006. 统计有效前缀数目 (Count Valid Prefixes)
    def countValidPrefixes(self, s: str) -> int:
        res = 0
        cnts = [0] * 2
        for x in s:
            cnts[int(x)] += 1
            if abs(cnts[0] - cnts[1]) <= 1:
                res += 1
        return res

    # 4010. 数对的最大强度 (Maximize Pair Strength Using GCD)
    def maxPairStrength(self, nums: list[int]) -> int:
        res = 0
        n = len(nums)
        for i in range(n):
            for j in range(i + 1, n):
                g = gcd(nums[i], nums[j])
                res = max(res, (nums[i] * nums[j]) // (g * g))
        return res

    # 4011. 按奇偶比统计子数组 I (Count Subarrays With Even Odd Ratio I)
    def countRatioSubarrays(self, nums: list[int], a: int, b: int) -> int:
        n = len(nums)
        res = 0
        for i in range(n):
            cnts = [0] * 2
            for j in range(i, n):
                cnts[nums[j] & 1] += 1
                if cnts[1] and cnts[0] * b <= cnts[1] * a:
                    res += 1
        return res

    # 4007. 栅栏的最宽宽度 (Widest Possible Fence)
    def maximumWidth(self, planks: list[int]) -> int:
        cnts = defaultdict(int)
        for p in planks:
            cnts[p] += 1
        pair = defaultdict(int)
        for x, c in cnts.items():
            pair[x] += c
            pair[x * 2] += c // 2
            for y, c2 in cnts.items():
                if y > x:
                    pair[x + y] += min(c, c2)
        return max(pair.values())

    # 4012. 统计每个班次结束后的未完成任务数 (Count of Unfinished Tasks After Each Shift)
    def countTasks(self, tasks: List[int], shifts: List[int]) -> List[int]:
        def bin_search(t: int) -> int:
            left = 0
            right = n
            while left <= right:
                mid = left + ((right - left) >> 1)
                if pre[mid] <= t:
                    left = mid + 1
                else:
                    right = mid - 1
            return left - 1

        n = len(tasks)
        pre = list(accumulate(tasks, initial=0))
        res = []
        s = 0
        for x in shifts:
            s += x
            # pre中 <= s 的最大值的索引
            i = bin_search(s)
            res.append(n - i)
            if i == n:
                s = 0
        return res

    # 4008. 击败所有怪物的最小初始强度 (Minimum Initial Strength to Defeat All Monsters)
    def minInitialStrength(self, monsters: list[int], boosts: list[list[int]]) -> int:
        def check(t: int) -> int:
            cur = t
            for i, m in enumerate(monsters):
                if cur + diff[i] < m:
                    return False
                cur = max(0, cur - m)
            return True

        n = len(monsters)
        diff = [0] * (n + 1)
        for l, r, v in boosts:
            diff[l] += v
            diff[r + 1] -= v
        for i in range(1, n + 1):
            diff[i] += diff[i - 1]
        left = 0
        right = sum(monsters)
        while left <= right:
            mid = left + ((right - left) >> 1)
            if check(mid):
                right = mid - 1
            else:
                left = mid + 1
        return right + 1

    # 1140. 石子游戏 II (Stone Game II)
    def stoneGameII(self, piles: List[int]) -> int:
        @cache
        def dfs(i: int, M: int, is_alice: bool) -> int:
            if i == n:
                return 0
            op = max if is_alice else min
            res = -inf if is_alice else inf
            s = 0
            for j in range(i, min(n, i + M * 2)):
                s += piles[j]
                res = op(
                    res,
                    dfs(j + 1, max(M, j - i + 1), not is_alice)
                    + (s if is_alice else 0),
                )
            return res

        n = len(piles)
        return dfs(0, 1, True)

    # 4014. 应用折扣后的最低总价 (Minimum Total Price After Applying Discounts)
    def minPrice(self, prices: list[int], discounts: list[int]) -> float:
        discounts.extend([0] * max(0, len(prices) - len(discounts)))
        prices.sort(reverse=True)
        discounts.sort(reverse=True)
        return sum(p * (100 - d) / 100 for p, d in zip(prices, discounts))

    # 4015. 树的加权和 (Weighted Sum of a Tree)
    def weightedSum(self, parent: list[int], nums: list[int]) -> int:
        def dfs_height(x: int, _h: int):
            nonlocal h
            h = max(h, _h)
            for y in g[x]:
                dfs_height(y, _h + 1)

        def dfs(x: int, d: int) -> int:
            res = nums[x] * (h - d + 1)
            for y in g[x]:
                res += dfs(y, d + 1)
            return res

        n = len(nums)
        g = [[] for _ in range(n)]
        for i, p in enumerate(parent):
            if i:
                g[p].append(i)
        h = 0
        dfs_height(0, 1)
        return dfs(0, 1)

    # 2029. 石子游戏 IX (Stone Game IX)
    def stoneGameIX(self, stones: List[int]) -> bool:
        def check(n: int, cnt: List[int]) -> bool:
            if cnt[1] == 0:
                return False
            cnt[1] -= 1
            # 第一回合 Alice 移除 1，后面两人交替移除 1 和 2，中途可以插入 cnt[0] 个 0
            rounds = 1 + min(cnt[1], cnt[2]) * 2 + cnt[0]
            if cnt[1] > cnt[2]:  # 可以再移除一个 1
                rounds += 1
            return rounds < n and rounds % 2 > 0

        cnt = [0] * 3
        for x in stones:
            cnt[x % 3] += 1

        n = len(stones)
        # 小技巧：交换 cnt[1] 和 cnt[2] 再调用 check，相当于 Alice 第一回合移除了 2
        return check(n, cnt.copy()) or check(n, [cnt[0], cnt[2], cnt[1]])

    # 4020. 电梯请求 I (Elevator Requests I)
    def elevatorRequests(self, n: int, requests: list[int]) -> int:
        return requests[0] + sum(abs(x - y) for x, y in pairwise(requests))

    # 4021. 得到旋转回文字符串的最少操作次数 I (Minimum Operations to Make a Rotated Palindrome I)
    def minOperations(self, s: str) -> int:
        n = len(s)
        res = inf
        for i in range(n):
            ss = s[i:] + s[:i]
            cur = i
            l, r = 0, n - 1
            while l < r:
                x = ord(ss[l]) - ord("a")
                y = ord(ss[r]) - ord("a")
                d = abs(x - y)
                cur += min(d, 26 - d)
                l += 1
                r -= 1
            res = min(res, cur)
        return res

    # 4024. 最近的可用无人机 (Nearest Available Drone)
    def nearestDrone(self, drones: list[list[int]], target: list[int]) -> int:
        d = inf
        res = -1
        for i, (x, y, r) in enumerate(drones):
            dis = abs(x - target[0]) + abs(y - target[1])
            if dis <= r and dis < d:
                d = dis
                res = i
        return res

    # 4025. 交通灯的最大等待时间 (Minimize the Maximum Waiting Time at Synchronized Traffic Lights)
    def minPenalty(self, period: int, lights: list[int], arrivalTime: list[int]) -> int:
        mx = max(lights)
        res = 0
        for a in arrivalTime:
            r = a % period
            if r < mx:
                continue
            res = max(res, period - r)
        return res

    # 4027. 电梯请求 III (Elevator Requests III)
    def elevatorRequests(self, n: int, start: int, requests: list[list[int]]) -> int:
        @cache
        def dfs(mask: int, i: int) -> int:
            mask ^= 1 << i
            t, x = requests[i]
            if mask == 0:
                return max(abs(x - start), t)
            c = mask
            res = inf
            while c:
                lb = (c & -c).bit_length() - 1
                res = min(res, dfs(mask, lb) + abs(requests[i][1] - requests[lb][1]))
                c &= c - 1
            return max(res, t)

        m = len(requests)
        return min(dfs((1 << m) - 1, i) for i in range(m))

    # 4026. 工位的最大间隔 (Maximum Gap Between Stations)
    def maximumGap(self, skill: str, station: str) -> int:
        m, n = len(skill), len(station)
        last = [0] * m
        j = m - 1
        for i in range(n - 1, -1, -1):
            if j >= 0 and skill[j] == station[i]:
                last[j] = i
                j -= 1
        res = 0
        j = 0
        for i, x in enumerate(station):
            if j + 1 < m and skill[j] == x:
                res = max(res, last[j + 1] - i)
                j += 1
        return res

    # 1563. 石子游戏 V (Stone Game V)
    def stoneGameV(self, stoneValue: List[int]) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i == j:
                return 0
            res = 0
            s = sum(stoneValue[i : j + 1])
            s1 = 0
            for k in range(i, j):
                s1 += stoneValue[k]
                s2 = s - s1
                if s1 > s2:
                    res = max(res, dfs(k + 1, j) + s2)
                elif s1 < s2:
                    res = max(res, dfs(i, k) + s1)
                else:
                    res = max(res, dfs(i, k) + s1, dfs(k + 1, j) + s1)
            return res

        n = len(stoneValue)
        res = dfs(0, n - 1)
        dfs.cache_clear()
        return res

    # 1386. 安排电影院座位 (Cinema Seat Allocation)
    def maxNumberOfFamilies(self, n: int, reservedSeats: List[List[int]]) -> int:
        d = defaultdict(int)
        for r, s in reservedSeats:
            s -= 1
            if s == 0 or s == 9:
                continue
            d[r] |= 1 << (s - 1)
        m1 = 0b00001111
        m2 = 0b11110000
        m3 = 0b11000011
        return (
            sum(m1 | v == m1 or m2 | v == m2 or m3 | v == m3 for v in d.values())
            + (n - len(d)) * 2
        )

    # 4030. 判断 ASCII 值回文 (Check ASCII Palindromic)
    def isPalindromic(self, s: str) -> bool:
        n = len(s)
        i, j = 0, n - 1
        while i <= j:
            x = bin(ord(s[i]))[2:].zfill(8)
            y = bin(ord(s[j]))[2:].zfill(8)
            if "".join(reversed(x)) != y:
                return False
            i += 1
            j -= 1
        return True

    # 4031. 找到所有数组中消失的数字 II (Find All Numbers Disappeared in an Array II)
    def findDisappearedNumbers(
        self, nums: list[int], lower: int, upper: int
    ) -> list[list[int]]:
        res = []
        s = set(nums)
        x = lower
        while x <= upper:
            y = x
            while y <= upper and y not in s:
                y += 1
            if y > x:
                res.append((x, y - 1))
                x = y
            else:
                x += 1
        return res

    # 4032. 至多 K 个不同质因数集合的最长子数组 (Longest Subarray With at Most K Distinct Prime Factors)
    def longestSubarray(self, nums: list[int], k: int) -> int:
        ## 将下面代码移至Solution外可通过##
        MX = 10**5 + 1
        p = [[] for _ in range(MX)]
        for i in range(2, MX):
            if len(p[i]) == 0:
                for j in range(i, MX, i):
                    p[j].append(i)
        ###############################
        d = defaultdict(int)
        j = 0
        res = 0
        for i, x in enumerate(nums):
            for y in p[x]:
                d[y] += 1
            while len(d) > k:
                for y in p[nums[j]]:
                    d[y] -= 1
                    if d[y] == 0:
                        del d[y]
                j += 1
            res = max(res, i - j + 1)
        return res

    # 2091. 从数组中移除最大值和最小值 (Removing Minimum and Maximum From Array)
    def minimumDeletions(self, nums: List[int]) -> int:
        n = len(nums)
        if n == 1:
            return 1
        mx, mn = -inf, inf
        id_mx, id_mn = -1, -1
        for i, x in enumerate(nums):
            if x > mx:
                mx = x
                id_mx = i
            if x < mn:
                mn = x
                id_mn = i
        res1 = min(id_mn, id_mx) + 1 + n - max(id_mn, id_mx)
        res2 = max(id_mx, id_mn) + 1
        res3 = n - min(id_mn, id_mx)
        return min(res1, res2, res3)

    # 4034. 象到达目标格子的最少移动步数 (Minimum Bishop Moves to Reach Target)
    def minBishopMoves(self, source: list[int], target: list[int]) -> int:
        sx, sy = source[0], source[1]
        tx, ty = target[0], target[1]
        if (sx + sy) % 2 != (tx + ty) % 2:
            return -1
        if sx + sy == tx + ty or sx - sy == tx - ty:
            return 1
        return 2

    # 4036. 字符对转换后字典序最大的字符串 (Lexicographically Largest String After Pair Transformations)
    def largestString(self, nums: list[int]) -> list[str]:
        res = []
        for x in nums:
            s1 = ["z" * (x // (1 << 25))]
            x %= 1 << 25
            s2 = []
            while x:
                lb = (x & -x).bit_length() - 1
                s2.append(chr(ord("a") + lb))
                x &= x - 1
            res.append("".join(s1 + list(reversed(s2))))
        return res

    # 4035. 最多有效分割位置 I (Maximum Valid Split Positions I)
    def maxValidSplits(self, nums: list[int]) -> int:
        def check(a: List[int]) -> int:
            m = len(a)
            if m <= 1:
                return 0
            suf = [1] * m
            suf[-1] = a[-1]
            for i in range(m - 2, -1, -1):
                suf[i] = gcd(suf[i + 1], a[i])
                if suf[i] == 1:
                    break
            g = 0
            cnt = 0
            for i, x in enumerate(a[:-1]):
                g = gcd(g, x)
                if g == suf[i + 1]:
                    cnt += 1
            return cnt

        n = len(nums)
        res = check(nums)
        for i in range(n):
            res = max(res, check(nums[:i] + nums[i + 1 :]))
        return res

    # 4038. 计算单个区间中出现的整数数量 (Count Integers Appearing in a Single Block)
    def countSpecialIntegers(self, nums: list[int]) -> int:
        d = defaultdict(list)
        for i, x in enumerate(nums):
            d[x].append(i)
        return sum(all(y - x == 1 for x, y in pairwise(_l)) for _l in d.values())

    # 4039. 解码值之和 (Sum of Decoded Numbers)
    def sumDecoded(self, nums: list[int]) -> int:
        res = 0
        MOD = 10**9 + 7
        for val in nums:
            w = val % 10
            d = val // 10
            x = int(str(d)[:w]) % MOD
            y = int(str(d)[w:]) % MOD
            res += pow(x, y, MOD)
            res %= MOD
        return res

    # 4040. 构造子集和的最少操作次数 I (Minimum Operations to Form Subset Sum I)
    def minOperations(self, nums: list[int], sum: int) -> int:
        # @cache (cache卡最后一个用例，手写memo可通过)
        def dfs(i: int, j: int) -> int:
            if j == 0:
                return 0
            if i < 0:
                return inf
            if memo[i][j] != -1:
                return memo[i][j]
            res = dfs(i - 1, j)
            x = nums[i]
            cnt = 0
            while j >= x << cnt:
                res = min(res, dfs(i - 1, j - (x << cnt)) + cnt)
                cnt += 1
            cnt = x.bit_length() - 1
            while cnt > 0 and x >> cnt <= j:
                res = min(res, dfs(i - 1, j - (x >> cnt)) + cnt)
                cnt -= 1
            memo[i][j] = res
            return res

        n = len(nums)
        memo = [[-1] * (sum + 1) for _ in range(n)]
        res = dfs(n - 1, sum)
        return res if res < inf else -1

    # 940. 不同的子序列 II (Distinct Subsequences II)
    def distinctSubseqII(self, s: str) -> int:
        last = [0] * 26
        res = 1
        MOD = 10**9 + 7
        for x in s:
            c = res
            res = ((res + c) - last[ord(x) - ord("a")]) % MOD
            last[ord(x) - ord("a")] = c
        return (res - 1) % MOD

    # 4043. 恰好有 K 对相等相邻字符的循环移位数量 (Count Rotations With Exactly K Equal Adjacent Pairs)
    def countRotations(self, s: str, k: int) -> int:
        n = len(s)
        cnt = sum(x == y for x, y in pairwise(s))
        res = int(cnt == k)
        for i in range(0, n - 1):
            cur = cnt
            if s[i] == s[i + 1]:
                cur -= 1
            if s[0] == s[-1]:
                cur += 1
            if cur == k:
                res += 1
        return res

    # 4044. 统计好循环移位的数量 (Count Good Cyclic Rotations)
    def countGoodRotations(self, nums: list[int]) -> int:
        s = sum(nums)
        n = len(nums)
        cur = sum(nums[: n // 2])
        res = 0
        for i, x in enumerate(nums):
            cur -= x
            cur += nums[(i + n // 2) % n]
            res += int(cur > s - cur)
        return res

    # 4045. 统计机器人组数 (Count Robot Groups)
    def countGroups(self, position: list[int], speed: list[int], distance: int) -> int:
        mn = speed[-1]
        ans = 1
        for i in range(len(speed) - 2, -1, -1):
            if speed[i] <= mn and position[i + 1] - position[i] > distance:
                mn = speed[i]
                ans += 1
        return ans

    # 4046. 至多 K 次转向的最小路径代价 (Minimum Cost Path With At Most K Turns)
    def minCost(self, grid: list[list[int]], k: int) -> int:
        m, n = len(grid), len(grid[0])
        dis = defaultdict(lambda: inf)
        dirs = (1, 0), (0, -1), (-1, 0), (0, 1)
        dis[(0, 0, -1, 4)] = grid[0][0]
        q = []
        # d, x, y, k, last_dir
        q.append((grid[0][0], 0, 0, -1, 4))
        heapq.heapify(q)
        while q:
            d, x, y, cur_k, last_dir = heapq.heappop(q)
            if x == m - 1 and y == n - 1:
                return d
            if d > dis[(d, x, y, cur_k, last_dir)]:
                continue
            for i, (dx, dy) in enumerate(dirs):
                nx, ny = x + dx, y + dy
                if 0 <= nx < m and 0 <= ny < n:
                    nxt_k = cur_k + (last_dir != i)
                    nd = d + grid[nx][ny]
                    if nxt_k <= k and nd < dis[(nx, ny, nxt_k, i)]:
                        dis[(nx, ny, nxt_k, i)] = nd
                        heapq.heappush(q, (nd, nx, ny, nxt_k, i))
        return -1

    # 4046. 至多 K 次转向的最小路径代价 (Minimum Cost Path With At Most K Turns)
    def minCost(self, grid: list[list[int]], k: int) -> int:
        @cache
        def dfs(i: int, j: int, cur_k: int, last_d: int) -> int:
            if i == m - 1 and j == n - 1:
                return grid[i][j]
            res = inf
            for id, (dx, dy) in enumerate(dirs):
                nx, ny = i + dx, j + dy
                if 0 <= nx < m and 0 <= ny < n:
                    nk = cur_k + (id != last_d)
                    if nk <= k:
                        res = min(res, dfs(nx, ny, nk, id))
            return res + grid[i][j]

        m, n = len(grid), len(grid[0])
        dirs = (1, 0), (0, -1), (-1, 0), (0, 1)
        res = dfs(0, 0, -1, -1)
        return res if res < inf else -1

    # 836. 矩形重叠 (Rectangle Overlap)
    def isRectangleOverlap(self, rec1: List[int], rec2: List[int]) -> bool:
        return max(rec1[0], rec2[0]) < min(rec1[2], rec2[2]) and max(
            rec1[1], rec2[1]
        ) < min(rec1[3], rec2[3])

    # 4048. 统计等间距出现整数数目 I (Count Values With Equally Spaced Occurrences I)
    def countSpecialIntegers(self, nums: list[int]) -> int:
        d = defaultdict(list)
        for i, x in enumerate(nums):
            d[x].append(i)
        res = 0
        for l in d.values():
            if len(l) == 3 and l[2] - l[1] == l[1] - l[0]:
                res += 1
        return res

    # 4049. 统计等间距出现整数数目 II (Count Values With Equally Spaced Occurrences II)
    def countSpecialIntegers(self, nums: list[int]) -> int:
        d = defaultdict(list)
        for i, x in enumerate(nums):
            d[x].append(i)
        res = 0
        for l in d.values():
            if len(l) >= 3:
                diff = l[1] - l[0]
                if all(y - x == diff for x, y in pairwise(l)):
                    res += 1
        return res

    # 4050. 得到恰好 N 分的最少天数 (Minimum Days to Score Exactly N Points)
    def minDays(self, n: int) -> int:
        # 预处理可提速
        @cache
        def dfs(i: int) -> int:
            if i == 0:
                return 0
            s = 1
            d = 1
            res = inf
            while s <= i:
                res = min(res, dfs(i - s) + d + 1)
                d += 1
                s += d
            return res

        return dfs(n) - 1

    # 4052. 行列循环移位 (Cyclically Shift Rows and Columns)
    def cyclicShift(
        self, n: int, grid: list[list[int]], rowShift: list[int], colShift: list[int]
    ) -> list[list[int]]:
        for i, r in enumerate(rowShift):
            nr = [0] * n
            for j, x in enumerate(grid[i]):
                nr[(j - r) % n] = x
            grid[i] = nr
        for i, l in enumerate(colShift):
            nl = [0] * n
            for j in range(n):
                x = grid[j][i]
                nl[(j - l) % n] = x
            for j in range(n):
                grid[j][i] = nl[j]
        return grid

    # 1401. 圆和矩形是否有重叠 (Circle and Rectangle Overlapping)
    def checkOverlap(
        self,
        radius: int,
        xCenter: int,
        yCenter: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> bool:
        # 找到在矩形中的到圆心 (xCenter, yCenter) 最近的点 (x, y)
        x = max(x1, min(xCenter, x2))
        y = max(y1, min(yCenter, y2))

        # 判断 (x, y) 是否在圆中
        return (x - xCenter) ** 2 + (y - yCenter) ** 2 <= radius**2

    # 4056. 统计相交区间对 I (Number of Intersecting Interval Pairs I)
    # 4057. 统计相交区间对 II (Number of Intersecting Interval Pairs II)
    def countIntersectingIntervals(self, intervals: list[list[int]]) -> int:
        def check() -> int:
            left = 0
            right = i - 1
            while left <= right:
                mid = left + ((right - left) >> 1)
                if intervals[mid][1] >= l:
                    right = mid - 1
                else:
                    left = mid + 1
            return right + 1

        intervals.sort(key=lambda o: o[1])
        res = 0
        for i, (l, _) in enumerate(intervals):
            res += i - check()
        return res

    # 4058. 一个子数组循环移动后的最大脉冲值 (Maximum Pulse Value After One Subarray Rotation)
    def maxValue(self, nums: List[int]) -> int:
        n = len(nums)
        for i in range(1, n, 2):
            nums[i] *= -1

        # i ：索引
        # j ：状态
        # k ：j == 1时，开始的索引的奇偶性
        @cache
        def dfs(i: int, j: int, k: int) -> int:
            if i == n:
                if j == 0 or j == 2:
                    return 0
                return -inf
            res = dfs(i + 1, j, k) + (nums[i] if j == 0 or j == 2 else -nums[i])
            # 0 -> 1
            # 1 -> 2
            if j == 0 or j == 1 and (k != i & 1):
                res = max(res, dfs(i + 1, j + 1, i & 1) - nums[i])
            return res

        res = dfs(0, 0, -1)
        dfs.cache_clear()
        return res

    # 1807. 替换字符串中的括号内容 (Evaluate the Bracket Pairs of a String)
    def evaluate(self, s: str, knowledge: List[List[str]]) -> str:
        d = defaultdict(str)
        for k, v in knowledge:
            d[k] = v
        last = -1
        res = []
        for i, x in enumerate(s):
            if x == "(":
                last = i
            elif x == ")":
                res.append(d.get(s[last + 1 : i], "?"))
                last = -1
            elif last == -1:
                res.append(s[i])
        return "".join(res)

    # 1190. 反转每对括号间的子串 (Reverse Substrings Between Each Pair of Parentheses)
    def reverseParentheses(self, s: str) -> str:
        st = []
        for x in s:
            if x == ")":
                cur = []
                while st[-1] != "(":
                    cur.append(st.pop())
                st.pop()
                st.extend(cur)
            else:
                st.append(x)
        return "".join(st)

    # 4061. 皇后到达目标格子的最少移动步数 (Minimum Queen Moves to Reach Target)
    def minQueenMoves(self, source: list[int], target: list[int]) -> int:
        sx, sy = source[0], source[1]
        tx, ty = target[0], target[1]
        if sx == tx and sy == ty:
            return 0
        if sx == tx or sy == ty or sx + sy == tx + ty or sx - sy == tx - ty:
            return 1
        return 2

    # 4062. 成对操作转化数组 (Transform Array Using Pair Operations)
    def canTransform(self, source: list[int], target: list[int]) -> bool:
        return sum(source) == sum(target)

    # 4063. 至多一次取反能被 K 整除的最长子数组 I (Longest Subarray Divisible by K with At Most One Negation I)
    def longestSubarray(self, nums: list[int], k: int) -> int:
        def check() -> int:
            d = defaultdict(int)
            d[0] = -1
            s = 0
            res = 0
            for r, x in enumerate(nums):
                s = (s + x) % k
                if s in d:
                    res = max(res, r - d[s])
                else:
                    d[s] = r
            return res

        n = len(nums)
        # 不取反
        res = check()
        # 取反
        for i in range(n):
            nums[i] *= -1
            res = max(res, check())
            nums[i] *= -1
        return res

    # 4065. 移除不同值重排数组 (Rearrange Array by Removing Distinct Values)
    def rearrangeArray(self, nums: list[int]) -> list[int]:
        cnts = [0] * 101
        for x in nums:
            cnts[x] += 1
        res = []
        while len(res) != len(nums):
            for i, c in enumerate(cnts):
                if c:
                    cnts[i] -= 1
                    res.append(i)
        return res

    # 4066. 至多一次替换后的最大相邻相等元素对数 (Maximum Equal Adjacent Pairs After at Most One Replacement)
    def maxEqualAdjacentPairs(self, nums: list[int]) -> int:
        base = 0
        cnt = defaultdict(int)

        for x, y in pairwise(nums):
            if x == y:
                base += 1
            else:
                # 把 (x,y) 和 (y,x) 都统一为 (x,y)
                if x > y:
                    x, y = y, x
                # 统计相邻且不相等的数对个数
                cnt[(x, y)] += 1

        max_cnt = max(cnt.values(), default=0)
        return base + max_cnt

    # 4067. 数对和受限的最长子数组 (Longest Subarray With Restricted Pair Sums)
    def maxSubarray(self, nums: list[int]) -> int:
        mx = max(nums)
        cnt_s = [0] * (mx * 2 + 1)
        cnt_d = [0] * (mx + 1)
        ans = left = 0

        # 枚举有效子数组的右端点为 i，那么左端点 left 最小是多少？
        for i, x in enumerate(nums):
            # x 进入窗口前，先判断：
            # 如果窗口中有两数之和等于 x，或者两数之差等于 x，那么必须缩小窗口
            while cnt_s[x] > 0 or cnt_d[x] > 0:
                y = nums[left]
                left += 1
                for z in nums[left:i]:
                    cnt_s[y + z] -= 1
                    cnt_d[abs(y - z)] -= 1

            # 用子数组 [left, i] 的长度更新答案的最大值
            ans = max(ans, i - left + 1)

            # 元素 x 进入窗口
            for y in nums[left:i]:
                cnt_s[x + y] += 1
                cnt_d[abs(x - y)] += 1

        return ans

    # 1614. 括号的最大嵌套深度 (Maximum Nesting Depth of the Parentheses)
    def maxDepth(self, s: str) -> int:
        d = 0
        res = 0
        for x in s:
            if x == "(":
                d += 1
                res = max(res, d)
            elif x == ")":
                d -= 1
        return res

    # 1111. 有效括号的嵌套深度 (Maximum Nesting Depth of Two Valid Parentheses Strings)
    def maxDepthAfterSplit(self, seq: str) -> list[int]:
        n = len(seq)
        st = []
        res = [0] * n
        for i, x in enumerate(seq):
            if x == "(":
                st.append(i)
            else:
                res[st.pop()] = res[i] = len(st) & 1
        return res

    # 32. 最长有效括号 (Longest Valid Parentheses)
    def longestValidParentheses(self, s: str) -> int:
        n = len(s)
        valid = [False] * n
        st = []
        for i, x in enumerate(s):
            if x == "(":
                st.append(i)
            elif st:
                valid[st.pop()] = valid[i] = True
        res = 0
        cnt = 0
        for v in valid:
            if v:
                cnt += 1
                res = max(res, cnt)
            else:
                cnt = 0
        return res

    # 678. 有效的括号字符串 (Valid Parenthesis String)
    def checkValidString(self, s: str) -> bool:
        @cache
        def dfs(i: int, j: int) -> bool:
            if i == n:
                return j == 0
            if j > n - i:
                return False
            if s[i] == "(":
                if dfs(i + 1, j + 1):
                    return True
            elif s[i] == ")":
                if j - 1 >= 0 and dfs(i + 1, j - 1):
                    return True
            elif dfs(i + 1, j + 1) or j - 1 >= 0 and dfs(i + 1, j - 1) or dfs(i + 1, j):
                return True
            return False

        n = len(s)
        return dfs(0, 0)

    # 856. 括号的分数 (Score of Parentheses)
    def scoreOfParentheses(self, s: str) -> int:
        def dfs(i: int, j: int) -> int:
            if i > j:
                return 0
            if i + 1 == j:
                return 1
            if s[i + 1] == ")":
                return 1 + dfs(i + 2, j)
            res = 0
            c = 0
            for k in range(i, j + 1):
                c += 1 if s[k] == "(" else -1
                if c == 0:
                    res = 2 * dfs(i + 1, k - 1) + dfs(k + 1, j)
                    break
            return res

        n = len(s)
        return dfs(0, n - 1)

    # 921. 使括号有效的最少添加 (Minimum Add to Make Parentheses Valid)
    def minAddToMakeValid(self, s: str) -> int:
        res = 0
        d = 0
        for x in s:
            d += 1 if x == "(" else -1
            if d < 0:
                res += 1
                d = 0
        return res + d

    # 301. 删除无效的括号 (Remove Invalid Parentheses)
    def removeInvalidParentheses(self, s: str) -> list[str]:
        target = left = 0
        for ch in s:
            if ch == "(":
                target += 1
                left += 1
            elif ch == ")" and left > 0:
                left -= 1
        target -= left  # 移除多余的 left 个左括号

        n = len(s)
        ans = []
        path = []

        # 当前枚举到 s[i]，已选 left 个左括号和 right 个右括号
        def dfs(i: int, left: int, right: int) -> None:
            # 剪枝（最后一个判断条件是剩余字符个数不足以让我们选出 target*2 个括号）
            if left < right or left > target or left + right + n - i < target * 2:
                return

            if i == n:  # 上面剪枝了，这里一定选了 target 个左右括号
                ans.append("".join(path))
                return

            ch = s[i]

            # 不选 ch
            if ch == "(" or ch == ")":
                # 后面所有等于 ch 的括号都不选
                # 如果不跳过这些括号，会导致「选 ch 不选 ch'」和「不选 ch 选 ch'」这两种情况都会加到 ans 中，这就重复了
                j = i + 1
                while j < n and s[j] == ch:
                    j += 1
                dfs(j, left, right)

            # 选 ch
            if ch == "(":
                left += 1
            elif ch == ")":
                right += 1
            path.append(ch)
            dfs(i + 1, left, right)
            path.pop()  # 恢复现场

        dfs(0, 0, 0)
        return ans

    # 301. 删除无效的括号 (Remove Invalid Parentheses)
    def removeInvalidParentheses(self, s: str) -> list[str]:
        def is_valid(s: str) -> bool:
            left = 0  # 未配对的左括号的个数
            for ch in s:
                if ch == "(":
                    left += 1
                elif ch == ")":
                    if left == 0:  # 右括号太多了
                        return False
                    left -= 1  # 左右括号配对
            return left == 0  # 所有左括号都要有对应的右括号

        cur = {s}  # 起点
        while True:
            ans = [t for t in cur if is_valid(t)]
            if ans:  # cur 中存在有效括号字符串
                return ans

            nxt = set()
            for t in cur:
                # 枚举删除 t[i]
                for i, ch in enumerate(t):
                    if ch == "(" or ch == ")":
                        nxt.add(t[:i] + t[i + 1 :])
            cur = nxt

    # 4070. 拨号的最少旋转次数 I (Minimum Rotations to Dial a Number I)
    def minRotations(self, s: str) -> int:
        res = 0
        pre = 0
        for x in s:
            x = int(x)
            d = abs(x - pre)
            res += min(d, 10 - d)
            pre = x
        return res

    # 4071. 拨号的最少旋转次数 II (Minimum Rotations to Dial a Number II)
    def minRotations(self, n: int, s: str) -> int:
        suf = [0] * n
        _s = 0
        last = 0
        for i in range(n - 1, -1, -1):
            x = int(s[i])
            d = abs(x - last)
            _s += min(d, 10 - d)
            suf[i] = _s
            last = x
        # 整个s反转
        res = suf[0]
        if res == 0:
            return 0
        pre = 0
        # 上一个
        last = 0
        d_1 = min(int(s[-1]), 10 - int(s[-1]))
        for i in range(n - 1):
            x = int(s[i])
            d = abs(x - last)
            pre += min(d, 10 - d)
            _add = abs(int(s[i]) - int(s[-1]))
            _min = min(_add, 10 - _add)
            res = min(res, pre + suf[i + 1] - d_1 + _min)
            last = x
            if res == 0:
                break
        return res

    # 4072. 一次删除后的最大交替子数组和 (Maximum Alternating Subarray Sum With One Deletion)
    def maxAlternatingSum(self, nums: list[int]) -> int:
        # 只需在 1186 的基础上增加参数 rev
        @cache
        # dfs(i, j, rev) 第i个位置、是否已经删除过元素（j == 0已经删除过；j == 1还未删除过）、rev是否需要对元素取反
        def dfs(i: int, j: int, rev: bool) -> int:
            if i == n:
                return -inf  # 子数组至少要有一个数，不合法
            x = -nums[i] if rev else nums[i]
            if j == 0:
                return max(dfs(i + 1, 0, not rev), 0) + x
            return max(dfs(i + 1, 1, not rev) + x, dfs(i + 1, 0, rev))

        n = len(nums)
        ans = max(max(dfs(i, 0, False), dfs(i, 1, False)) for i in range(n))
        dfs.cache_clear()
        return ans

    # 2089. 找出数组排序后的目标下标 (Find Target Indices After Sorting Array)
    def targetIndices(self, nums: List[int], target: int) -> List[int]:
        cnt = 0
        id = 0
        for x in nums:
            if x == target:
                cnt += 1
            elif x < target:
                id += 1
        return [x for x in range(id, id + cnt)]

    # 4083. 使相邻元素按位异或非零的最少删除次数 (Minimum Deletions to Make Array Sharp)
    def minDeletions(self, nums: list[int]) -> int:
        return sum(x == y for x, y in pairwise(nums))

    # 4084. 有向网格中的最后访问单元格 (Last Visited Cell in a Directional Grid)
    def lastVisitedCell(self, grid: list[list[str]]) -> list[int]:
        m, n = len(grid), len(grid[0])
        dir = defaultdict(tuple)
        dir["L"] = (0, -1)
        dir["R"] = (0, 1)
        dir["D"] = (1, 0)
        dir["U"] = (-1, 0)
        last = (0, 0)
        vis = set()
        vis.add(last)
        while True:
            last_x, last_y = last[0], last[1]
            dx, dy = dir[grid[last_x][last_y]][0], dir[grid[last_x][last_y]][1]
            x, y = last_x + dx, last_y + dy
            if not (0 <= x < m and 0 <= y < n) or (x, y) in vis:
                return last
            vis.add((x, y))
            last = (x, y)

    # 4085. 找到颜色树的根 (Find Root of a Colored Tree)
    def findColoredRoot(self, edges: list[list[int]], colors: str) -> int:
        def check(x: int, fa: int) -> bool:
            # 非根结点有超过3个子节点 (根结点一定只有最多两个子节点)
            if len(g[x]) > 3:
                return False
            nxt_c = (d[colors[x]] + 1) % 3
            for y in g[x]:
                if y == fa:
                    continue
                if d[colors[y]] != nxt_c:
                    return False
                if not check(y, x):
                    return False
            return True

        n = len(colors)
        legal = [True] * n
        g = [[] for _ in range(n)]
        for u, v in edges:
            g[u].append(v)
            g[v].append(u)
        d = defaultdict(int)
        d["R"] = 0
        d["B"] = 1
        d["W"] = 2
        for i, _l in enumerate(g):
            if len(_l) > 2:
                legal[i] = False
                continue
            x = (d[colors[i]] + 1) % 3
            for y in _l:
                if d[colors[y]] != x:
                    legal[i] = False
                    break
        for i, b in enumerate(legal):
            if b and check(i, -1):
                return i
        return -1

    # 4078. 连续三项斐波那契数之和 (Three Fibonacci Sum)
    def threeFibonacciSum(self, n: int) -> bool:
        if n & 1:
            return False
        n >>= 1
        a = 0
        b = 1
        while b <= n:
            c = a + b
            if c == n:
                return True
            a = b
            b = c
        return False

    # 4079. 选择质数子集 I (Prime Subset Selection I)
    def maxPrimes(self, n: int, s: int) -> list[int]:
        ########################
        #  将以下内容移到solution外，可加速
        MX = 10**6 + 1
        primes = [True] * MX
        for i in range(2, MX):
            if primes[i]:
                for j in range(i * i, MX, i):
                    primes[j] = False
        #########################
        res = []
        _s = 0
        for i, b in enumerate(primes[2 : n + 1], start=2):
            if i >= 2 and b:
                if _s + i > s:
                    break
                _s += i
                res.append(i)
        return res

    # 4080. 设计公交车座位预订系统 (Design Bus Seat Booking System)
    class BusBooking:

        def __init__(self, n: int):
            self.a = [[0] * 4 for _ in range(n + 1)]
            # 最小时间开销
            self.min_tot = 0
            # 总时间
            self.act_tot = 0

        def toggle(self, seat: str) -> None:
            c = ord(seat[0]) - ord("A")
            r = int(seat[1:])
            # 如果该位置被占用，则释放
            if self.a[r][c]:
                self.act_tot -= self.a[r][c]
                self.a[r][c] = 0
                self.min_tot -= 1
            # 可占用
            else:
                if (
                    c == 1
                    or c == 2
                    or c == 0
                    and self.a[r][1] == 0
                    or c == 3
                    and self.a[r][2] == 0
                ):
                    self.a[r][c] = 1
                else:
                    self.a[r][c] = 3
                self.act_tot += self.a[r][c]
                self.min_tot += 1

        def getTotalTime(self) -> int:
            return self.act_tot

        def getMinTime(self) -> int:
            return self.min_tot

    # 3942. 排序排列的最少操作数 (Minimum Operations to Sort a Permutation)
    def minOperations(self, nums: List[int]) -> int:
        n = len(nums)
        if n == 1:
            return 0
        id_0 = -1
        id_n_1 = -1
        for i, x in enumerate(nums):
            if x == 0:
                id_0 = i
            if x == n - 1:
                id_n_1 = i
        inc, dec = True, True
        for i in range(n - 1):
            j = (i + id_0) % n
            if nums[j] > nums[(j + 1) % n]:
                inc = False
            k = (i + id_n_1) % n
            if nums[k] < nums[(k + 1) % n]:
                dec = False
        if not inc and not dec:
            return -1
        if inc:
            return min(id_0, n - id_0 + 2)
        return min(id_0 + 2, n - id_0)

    # 2409. 统计共同度过的日子数 (Count Days Spent Together)
    def countDaysTogether(
        self, arriveAlice: str, leaveAlice: str, arriveBob: str, leaveBob: str
    ) -> int:
        def check(s: str) -> int:
            d = 0
            month_of_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            for i in range(0, int(s[:2]) - 1):
                d += month_of_days[i]
            return d + int(s[3:])

        return max(
            0, check(min(leaveAlice, leaveBob)) - check(max(arriveAlice, arriveBob)) + 1
        )

    # 1254. 统计封闭岛屿的数目 (Number of Closed Islands)
    def closedIsland(self, grid: list[list[int]]) -> int:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def is_connected(self, p1: int, p2: int) -> bool:
                return self.get_root(p1) == self.get_root(p2)

            def union(self, p1: int, p2: int):
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if r1 == r2:
                    return
                if self.rank[r1] < self.rank[r2]:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r1] += 1

        def cal(i: int, j: int) -> int:
            return i * n + j

        m, n = len(grid), len(grid[0])
        dummy = m * n
        u = union(m * n + 1)
        for i, r in enumerate(grid):
            for j, x in enumerate(r):
                if x == 0:
                    if i == 0 or j == 0 or i == m - 1 or j == n - 1:
                        u.union(cal(i, j), dummy)
                    else:
                        if grid[i - 1][j] == 0:
                            u.union(cal(i, j), cal(i - 1, j))
                        if grid[i + 1][j] == 0:
                            u.union(cal(i, j), cal(i + 1, j))
                        if grid[i][j - 1] == 0:
                            u.union(cal(i, j), cal(i, j - 1))
                        if grid[i][j + 1] == 0:
                            u.union(cal(i, j), cal(i, j + 1))
        s = set()
        for i, r in enumerate(grid):
            for j, x in enumerate(r):
                if x == 0:
                    _root = u.get_root(cal(i, j))
                    s.add(_root)
        s.discard(u.get_root(dummy))
        return len(s)

    # 4074. 和为目标值的最大乘积对 (Maximum Product Pair With Target Sum)
    def maxProductPair(self, nums: list[int], target: int) -> list[int]:
        d = defaultdict(int)
        mx_mul = -inf
        res = [-1, -1]
        for i, x in enumerate(nums):
            if target - x in d and target - x != x and x * (target - x) > mx_mul:
                mx_mul = x * (target - x)
                res = [i, d[target - x]]
            d[x] = i
        return sorted(res, key=lambda o: -nums[o])

    # 4088. 峰值与谷值的差 (Difference Between Peaks and Valleys)
    def peakValleyDifference(self, nums: list[int]) -> int:
        res = 0
        for i in range(1, len(nums) - 1):
            if nums[i - 1] < nums[i] > nums[i + 1]:
                res += nums[i]
            elif nums[i - 1] > nums[i] < nums[i + 1]:
                res -= nums[i]
        return res

    # 4089. 统计宽界子数组的数目 (Count Subarrays With Loose Bounds)
    def countSubarrays(self, nums: list[int], minK: int, maxK: int) -> int:
        res = 0
        cnt = 0
        for x in nums:
            if x < minK or x > maxK:
                cnt = 0
                continue
            cnt += 1
            res += cnt
        return res

    # 4090. 统计神奇子字符串对 I (Count Magical Substring Pairs I)
    # 4091. 统计神奇子字符串对 II (Count Magical Substring Pairs II)
    def countMagicalPairs(self, s: str) -> int:
        def check_left(k: int) -> List[int]:
            cnts0 = [0] * 26
            c0 = 0
            j0 = 0

            cnts1 = [0] * 26
            c1 = 0
            j1 = 0

            left = [0] * n

            for i, x in enumerate(s):
                id = ord(x) - ord("a")
                cnts0[id] += 1
                cnts1[id] += 1
                if cnts0[id] == 1:
                    c0 += 1
                if cnts1[id] == 1:
                    c1 += 1

                while c0 >= k:
                    id = ord(s[j0]) - ord("a")
                    cnts0[id] -= 1
                    if cnts0[id] == 0:
                        c0 -= 1
                    j0 += 1

                while c1 > k:
                    id = ord(s[j1]) - ord("a")
                    cnts1[id] -= 1
                    if cnts1[id] == 0:
                        c1 -= 1
                    j1 += 1

                left[i] = j0 - j1
            return left

        def check_right(k: int, left: List[int]) -> int:
            cnts0 = [0] * 26
            c0 = 0
            j0 = n - 1

            cnts1 = [0] * 26
            c1 = 0
            j1 = n - 1

            res = 0

            for i in range(n - 1, 0, -1):
                x = s[i]
                id = ord(x) - ord("a")
                cnts0[id] += 1
                cnts1[id] += 1
                if cnts0[id] == 1:
                    c0 += 1
                if cnts1[id] == 1:
                    c1 += 1

                while c0 >= k:
                    id = ord(s[j0]) - ord("a")
                    cnts0[id] -= 1
                    if cnts0[id] == 0:
                        c0 -= 1
                    j0 -= 1

                while c1 > k:
                    id = ord(s[j1]) - ord("a")
                    cnts1[id] -= 1
                    if cnts1[id] == 0:
                        c1 -= 1
                    j1 -= 1
                res += left[i - 1] * (j1 - j0)
            return res

        res = 0
        n = len(s)
        _m = 0
        for x in s:
            _m |= 1 << (ord(x) - ord("a"))
        for c in range(_m.bit_count()):
            left = check_left(c + 1)
            res += check_right(c + 1, left)
        return res

    # 4075. 最长有韧性的子数组 I (Longest Resilient Subarray I)
    # 4076. 最长有韧性的子数组 II (Longest Resilient Subarray II)
    def resilientSubarray(self, nums: list[int], k: int) -> int:
        res = 0
        j = -1
        pre = 0
        for i, x in enumerate(nums):
            pre = (pre + x) % k
            if pre == x % k:
                res = max(res, i - j)
            if i == len(nums) - 1 or x % k != nums[i + 1] % k:
                j = i
                pre = 0
        return res

    # 4092. 二进制位得分 (Binary Digit Score)
    def calculateScore(self, a: int, b: int) -> int:
        s1 = a.bit_count()
        s2 = b.bit_count()
        if s1 >= s2:
            return s1 * s2
        return s2 // s1

    # 4093. 至多 K 次数字重排后的最大和 (Maximize Sum After At Most K Digit Rearrangements)
    def maximizeSum(self, nums: list[int], k: int) -> int:
        n = len(nums)
        a = [0] * n
        for i, x in enumerate(nums):
            cnts = [0] * 10
            while x:
                x, m = divmod(x, 10)
                cnts[m] += 1
            t = 0
            for j in range(9, -1, -1):
                while cnts[j]:
                    t = t * 10 + j
                    cnts[j] -= 1
            a[i] = t
        idx = [i for i in range(n)]
        idx.sort(key=lambda o: (nums[o] - a[o], nums[o]))
        res = 0
        for id in idx:
            if k:
                res += a[id]
                k -= 1
            else:
                res += nums[id]
        return res

    # 4081. 选择质数子集 II (Prime Subset Selection II)
    def maxPrimeSubset(self, n: int, s: int) -> list[int]:
        @cache
        def dfs(i: int, j: int) -> int:
            if i == len(a):
                return j
            res = dfs(i + 1, j)
            if j + a[i] <= s:
                res = max(res, dfs(i + 1, j + a[i]))
            return res

        @cache
        def dfs2(i: int, j: int) -> int:
            if i == len(a):
                return 0 if j == _s else inf
            res = dfs2(i + 1, j)
            if j + a[i] <= _s:
                res = min(res, dfs2(i + 1, j + a[i]) + 1)
            return res

        def make_ans(i: int, j: int, k: int):
            if i == len(a):
                return
            # 选
            if dfs(i + 1, j + a[i]) == dfs(i, j) and dfs2(i + 1, j + a[i]) + 1 == dfs2(
                i, j
            ):
                res.append(a[i])
                make_ans(i + 1, j + a[i], k + 1)
                return
            # 不选
            make_ans(i + 1, j, k)

        p = [True] * (n + 1)
        p[0] = p[1] = False
        for i in range(2, n + 1):
            if p[i]:
                for j in range(i * i, n + 1, i):
                    p[j] = False
        a = []
        for i in range(2, n + 1):
            if p[i]:
                a.append(i)
        # 从a中选出一些数，不超过s的情况下，使得选出的数的和最大
        _s = dfs(0, 0)
        if _s == 0:
            return []
        # 从a中选出一些数，在和恰好为_s的情况下，选出的数的个数最少
        d = dfs2(0, 0)
        res = []
        # make_ans(i, j, k) 第i位，和为j，选了k个数
        make_ans(0, 0, 0)
        dfs.cache_clear()
        dfs2.cache_clear()
        return res

    # 4094. 统计频次阶梯子数组的数目 I (Count Frequency Staircase Subarrays I)
    def countStaircase(self, nums: list[int]) -> int:
        res = 0
        n = len(nums)
        for i in range(n):
            # val首次出现的位置pos
            k = 0
            val_to_pos = defaultdict(int)
            # val的出现次数
            val_to_cnt = defaultdict(int)
            for j in range(i, n):
                x = nums[j]
                if x not in val_to_pos:
                    k += 1
                    val_to_pos[x] = k
                val_to_cnt[x] += 1
                if n - i < (1 + k) * k / 2:
                    break
                if val_to_cnt[x] > val_to_pos[x]:
                    break
                if (1 + k) * k // 2 == j - i + 1:
                    res += 1
        return res

    # 462. 最小操作次数使数组元素相等 II (Minimum Moves to Equal Array Elements II)
    def minMoves2(self, nums: List[int]) -> int:
        nums.sort()
        return sum(abs(x - nums[len(nums) // 2]) for x in nums)

    # 4097. 合并整数后的最小值 (Minimum Value of Merged Integers)
    def minMergedInteger(self, nums: list[int]) -> int:
        return min(int(str(nums[i]) + str(nums[i + 1])) for i in range(0, len(nums), 2))

    # 4098. 最小化 GCD 连通数组的最大值 (Minimize the Maximum Value of GCD-Connected Array)
    def minimumMaxValue(self, n: int, index: int, value: int) -> int:
        if value == 1:
            return -1
        prime = True
        min_fac = value
        for i in range(2, int(value**0.5) + 1):
            if value % i == 0:
                prime = False
                min_fac = i
                break
        if prime and index or not prime and (value - min_fac) // 2 < index:
            return -1
        res = value + min_fac
        res += (n - index - 2) * 2
        return res

    # 4100. 平衡异或路径的最小开销 (Minimum Cost Path With Even XOR Parity)
    def minActivationCost(self, edges: list[list[int]], values: list[int]) -> int:
        res = inf
        n = len(values)
        mn = [inf] * n
        for u, v, c in edges:
            vx = values[u].bit_count() % 2
            vy = values[v].bit_count() % 2
            if vx == vy:
                res = min(res, c)
            else:
                center = u if vx == 0 else v
                res = min(res, mn[center] + c)
                mn[center] = min(mn[center], c)
        return res if res < inf else -1

    # 4100. 平衡异或路径的最小开销 (Minimum Cost Path With Even XOR Parity)
    def minActivationCost(self, edges: list[list[int]], values: list[int]) -> int:
        def dfs(x: int, fa: int, p_ones: int) -> List[int]:
            nonlocal res
            p_val = values[x].bit_count() % 2
            p_ones ^= p_val
            min_sum = [inf, inf]
            min_sum[p_ones] = 0

            for y, c in g[x]:
                if y == fa:
                    continue
                mn = dfs(y, x, p_ones)
                mn[0] += c
                mn[1] += c
                res = min(res, min_sum[0] + mn[p_val], min_sum[1] + mn[p_val ^ 1])
                min_sum[0] = min(min_sum[0], mn[0])
                min_sum[1] = min(min_sum[1], mn[1])
            return min_sum

        n = len(values)
        g = [[] for _ in range(n)]
        for u, v, c in edges:
            g[u].append((v, c))
            g[v].append((u, c))
        res = inf
        dfs(0, -1, 0)
        return res if res < inf else -1

    # 4099. 将锁定数组排序的最少操作次数 (Minimum Operations to Sort With Locked Indices)
    def minOperations(self, nums: list[int], locked: list[int], k: int) -> int:
        # 求逆序对，还需掌握树状数组方法
        def check(i: int, j: int) -> int:
            if i == j:
                return 0
            res = 0
            for k in range(i, j):
                if nums[k] > nums[j]:
                    res += 1
            return res

        n = len(nums)
        res = i = 0
        while i < n:
            if nums[i] == i + 1:
                i += 1
                continue
            mx = -1
            j = i
            while j < n and mx != j:
                if locked[j]:
                    if k == 0:
                        return -1
                    k -= 1
                    res += 1
                res += check(i, j)
                mx = max(mx, nums[j])
                j += 1
            i = j
        return res

    # 1385. 两个数组间的距离值 (Find the Distance Value Between Two Arrays)
    def findTheDistanceValue(self, arr1: List[int], arr2: List[int], d: int) -> int:
        n = len(arr2)
        arr1.sort()
        arr2.sort()
        res = i = 0
        for x in arr1:
            cur = x - d
            while i < n and arr2[i] < cur:
                i += 1
            if i == n or arr2[i] - cur > d * 2:
                res += 1
        return res

    # 1882. 使用服务器处理任务 (Process Tasks Using Servers)
    def assignTasks(self, servers: List[int], tasks: List[int]) -> List[int]:
        def release():
            while busy and busy[0][0] <= now:
                _, j = heapq.heappop(busy)
                heapq.heappush(idle, (servers[j], j))

        idle = []
        heapq.heapify(idle)
        for i, s in enumerate(servers):
            heapq.heappush(idle, (s, i))
        busy = []
        heapq.heapify(busy)
        res = []
        now = 0
        for i, t in enumerate(tasks):
            now = max(now, i)
            release()
            if len(idle) == 0:
                now = busy[0][0]
                release()
            _, j = heapq.heappop(idle)
            res.append(j)
            heapq.heappush(busy, (now + t, j))
        return res

    # 4106. 找出两个字符串的不匹配片段 (Find Mismatched Segments Between Two Strings)
    def findMismatchedSegments(self, s1: str, s2: str) -> list[list[str]]:
        res = []
        i = 0
        n = len(s1)
        while i < n:
            if s1[i] == s2[i]:
                i += 1
                continue
            j = i
            while j < n and s1[j] != s2[j]:
                j += 1
            res.append((s1[i:j], s2[i:j]))
            i = j
        return res

    # 4107. 统计有效后缀排序的数量 I (Count Valid Suffix Sorts I)
    def countSuffix(self, nums: list[int], target: list[int]) -> int:
        res = 0
        n = len(nums)
        left = n
        for i, (x, y) in enumerate(zip(nums, target)):
            if x != y:
                left = i
                break
        diff = defaultdict(int)
        for i in range(n - 1, -1, -1):
            if i < n - 1 and target[i] < target[i + 1]:
                break
            diff[nums[i]] += 1
            diff[target[i]] -= 1
            if diff[target[i]] == 0:
                del diff[target[i]]
            if diff[nums[i]] == 0:
                del diff[nums[i]]
            if len(diff) == 0 and i <= left:
                res += 1
        return res

    # 4102. 统计有效子字符串 I (Count Valid Substrings I)
    def countValidSubstrings(self, s: str) -> int:
        cnt = 0
        last = 0
        for i, x in enumerate(s):
            if i >= 2 and x == "c" and s[i - 1] == "b" and s[i - 2] == "a":
                last = i - 1
            cnt += last
        return (len(s) + 1) * len(s) // 2 - cnt

    # 4103. 按类型和颜色删除元素 (Remove Elements by Type and Color)
    def canRemoveAll(
        self, types: list[int], colors: list[int], groupSize: list[int]
    ) -> bool:
        st = [[-1, 0, 0]]
        for t, c in zip(types, colors):
            if st[-1][0] == t and st[-1][1] == c:
                st[-1][-1] += 1
            else:
                st.append([t, c, 1])
            if groupSize[st[-1][0]] == st[-1][-1]:
                st.pop()
        return len(st) == 1

    # 4104. 统计有效子字符串 II (Count Valid Substrings II)
    def countValidSubstrings(self, s: str) -> int:
        last_a = last_ab = last_abc = -1
        res = 0
        for i, x in enumerate(s):
            if x == "a":
                last_a = i
            elif x == "b":
                last_ab = last_a
            else:
                last_abc = last_ab
            res += i - last_abc
        return res

    # 3364. 最小正和子数组 (Minimum Positive Sum Subarray)
    def minimumSumSubarray(self, nums: List[int], l: int, r: int) -> int:
        ans = inf
        s = list(accumulate(nums, initial=0))
        sl = SortedList()  # sortedcontainers
        for j in range(l, len(nums) + 1):
            sl.add(s[j - l])
            k = sl.bisect_left(s[j])
            if k:
                ans = min(ans, s[j] - sl[k - 1])
            if j >= r:
                sl.remove(s[j - r])
        return -1 if ans == inf else ans

    # 2243. 计算字符串的数字和 (Calculate Digit Sum of a String)
    def digitSum(self, s: str, k: int) -> str:
        while len(s) > k:
            cur = ""
            for i in range(0, len(s), k):
                sub = s[i : min(len(s), i + k)]
                _sum = sum(int(x) for x in sub)
                cur += str(_sum)
            s = cur
        return s

    # 4111. 统计一致子数组数目 I (Count Consistent Subarrays I)
    def countConsistent(self, nums: list[int]) -> int:
        res = 0
        n = len(nums)
        for i in range(n):
            _and = -1
            _min = inf
            for j in range(i, n):
                _and &= nums[j]
                _min = min(_min, nums[j])
                if _and == _min:
                    res += 1
        return res

    # 4112. 将子树置零后的最大得分 (Maximize Score After Zeroing Subtrees)
    def maxScore(self, parent: list[int], op: list[int], score: list[int]) -> int:
        def dfs(x: int) -> int:
            _min = inf
            s = score[x]
            for y in g[x]:
                cur = dfs(y)
                _min = min(cur, _min)
                s += cur
            # op == 1 恰好去除一个
            if op[x]:
                if _min < inf:
                    s -= _min
            # op == 0，至多去除一个
            elif _min < 0:
                s -= _min
            return s

        n = len(op)
        g = [[] for _ in range(n)]
        for i, p in enumerate(parent):
            if i:
                g[p].append(i)
        return dfs(0)

    # 4113. 整除和博弈 (Game of Divisible Sums)
    def maxDifference(self, nums: list[int]) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i == n:
                return 0
            res = -inf if j == 1 else inf
            op = max if j == 1 else min
            s = 0
            for k in range(i, min(n, i + 2)):
                s += nums[k]
                if s % 3 == 0:
                    res = op(res, dfs(k + 1, -j) + j * s)
                else:
                    res = op(res, dfs(k + 1, j) + j * s)
            return res

        n = len(nums)
        return dfs(0, 1)

    # 2567. 修改两个元素的最小分数 (Minimum Score by Changing Two Elements)
    def minimizeSum(self, nums: List[int]) -> int:
        _max1, _max2, _max3 = -inf, -inf, -inf
        _min1, _min2, _min3 = inf, inf, inf
        for x in nums:
            if x >= _max1:
                _max3 = _max2
                _max2 = _max1
                _max1 = x
            elif x >= _max2:
                _max3 = _max2
                _max2 = x
            elif x >= _max3:
                _max3 = x

            if x <= _min1:
                _min3 = _min2
                _min2 = _min1
                _min1 = x
            elif x <= _min2:
                _min3 = _min2
                _min2 = x
            elif x <= _min3:
                _min3 = x
        return min(_max2 - _min2, _max1 - _min3, _max3 - _min1)

    # 1352. 最后 K 个数的乘积 (Product of the Last K Numbers)
    class ProductOfNumbers:

        def __init__(self):
            self.a = [1]

        def add(self, num: int) -> None:
            if num == 0:
                self.a = [1]
            else:
                self.a.append(self.a[-1] * num)

        def getProduct(self, k: int) -> int:
            if len(self.a) <= k:
                return 0
            return self.a[-1] // self.a[-k - 1]

    # 4116. 下雨天安排伞 (Assign Umbrella on Rainy Days)
    def assignUmbrella(self, rain: list[int]) -> list[str]:
        n = len(rain)
        res = []
        cnt_alice = 0
        cnt_bob = 0
        for i, x in enumerate(rain):
            if x:
                # 都需要伞
                if i < n - 1 and rain[i + 1]:
                    if cnt_bob < cnt_alice:
                        res.append("Bob")
                        cnt_bob += 1
                    else:
                        res.append("Alice")
                        cnt_alice += 1
                else:
                    res.append("Bob")
                    cnt_bob += 1
            else:
                res.append("None")
        return res

    # 4117. 求和操作以后的最小极差 (Minimum Range After Sum Operations)
    def minRange(self, a: int, b: int, c: int) -> int:
        _l = [a, b, c]
        _l.sort()
        return min(_l[-1] - _l[0], _l[1])

    # 4120. 统计优势元素的数量 (Count Dominant Elements)
    def countDominantElements(self, nums: list[int]) -> int:
        n = len(nums)
        res = 0
        for i, x in enumerate(nums):
            cnt = max(1, int(i - 1 >= 0) + int(i < n - 1))
            s = nums[i - 1] if i - 1 >= 0 else 0
            s += nums[i + 1] if i < n - 1 else 0
            res += s <= x * cnt
        return res

    # 4122. 信号激活的最早时刻 (Earliest Signal Activation Times)
    def earliestActivationTimes(
        self, n: int, edges: list[list[int]], requiredSignals: list[int]
    ) -> list[int]:
        requiredSignals[0] = 1
        g = [[] for _ in range(n)]
        for u, v, delay in edges:
            g[u].append((v, delay))
        dis = [-1] * n
        dis[0] = 0
        # t, x
        q = [(0, 0)]
        heapq.heapify(q)
        while q:
            t, x = heapq.heappop(q)
            requiredSignals[x] -= 1
            if requiredSignals[x]:
                continue
            dis[x] = t
            for y, delay in g[x]:
                heapq.heappush(q, (t + delay, y))
        return dis

    # 4121. 使数组中所有元素相等的最小成本 (Minimum Cost to Make All Array Elements Equal)
    def minCost(self, nums: list[int]) -> int:
        n = len(nums)
        i = 0
        res = inf
        while i < n:
            j = i
            while j < n and nums[j] == nums[i]:
                j += 1
            l, r = i, j - 1
            if l == r and (l == 0 or r == n - 1):
                i = j
                continue
            cur = 0
            if l > 0:
                cur += nums[l] * l
            if r < n - 1:
                cur += nums[r] * (n - r - 1)
            res = min(res, cur)
            if res == 0:
                break
            i = j
        return res

    # 4123. 删除数组的最小代价 (Minimum Cost to Delete Array)
    def minCost(self, nums: list[int]) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i == len(a):
                return 0 if j == 0 else inf
            return min(dfs(i + 1, j), dfs(i + 1, j ^ 1) + a[i])

        n = len(nums)
        a = nums[1 : n - 1]
        return nums[0] + nums[-1] + dfs(0, 0)

    # 4123. 删除数组的最小代价 (Minimum Cost to Delete Array)
    def minCost(self, nums: list[int]) -> int:
        res = nums[0] + nums[-1]
        a = sorted(nums[1:-1])
        for i in range(1, len(a), 2):
            s = a[i - 1] + a[i]
            if s >= 0:
                break
            res += s
        return res

    # 4123. 删除数组的最小代价 (Minimum Cost to Delete Array)
    def minCost(self, nums: list[int]) -> int:
        n = len(nums)
        res = nums[0] + nums[-1]
        max_neg = -inf
        min_pos = inf
        cnt_neg = 0
        for i in range(1, n - 1):
            if nums[i] < 0:
                res += nums[i]
                max_neg = max(max_neg, nums[i])
                cnt_neg ^= 1
            else:
                min_pos = min(min_pos, nums[i])
        # 选了偶数个负数
        if cnt_neg == 0:
            return res
        # 选了奇数个负数
        return min(res - max_neg, res + min_pos)

    # 2076. 处理含限制条件的好友请求 (Process Restricted Friend Requests)
    def friendRequests(
        self, n: int, restrictions: List[List[int]], requests: List[List[int]]
    ) -> List[bool]:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def union(self, p1: int, p2: int):
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if r1 < r2:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        u = union(n)
        res = []
        for r1, r2 in requests:
            x = u.get_root(r1)
            y = u.get_root(r2)
            if x == y:
                res.append(True)
                continue
            for r3, r4 in restrictions:
                p = u.get_root(r3)
                q = u.get_root(r4)
                if p == x and q == y or p == y and q == x:
                    res.append(False)
                    break
            else:
                u.union(x, y)
                res.append(True)
        return res

    # 1357. 每隔 n 个顾客打折 (Apply Discount Every n Orders)
    class Cashier:

        def __init__(
            self, n: int, discount: int, products: list[int], prices: list[int]
        ):
            self.d = defaultdict(int)
            for prod, price in zip(products, prices):
                self.d[prod] = price
            self.n = n
            self.discount = discount
            self.cnt = 0

        def getBill(self, product: list[int], amount: list[int]) -> float:
            self.cnt = (self.cnt + 1) % self.n
            s = sum(self.d[p] * a for p, a in zip(product, amount))
            if self.cnt == 0:
                s -= s * self.discount * 0.01
            return s

    # 4125. 找出镜像例外 (Find the Mirror Exception)
    def findMirrorException(self, nums: list[int]) -> int:
        s = set(nums)
        for x in s:
            rev = 0
            c = x
            while x:
                x, m = divmod(x, 10)
                rev = rev * 10 + m
            if rev not in s:
                return c
        return -1

    # 4126. 统计有效的 K 距离字符串数目 (Count Valid K-Distance Strings)
    def countValidStrings(self, n: int, k: int) -> int:
        # 以下代码放在class外部可加速
        MOD = 10**9 + 7
        MX = 10**5 + 1
        POW_25 = [1] * MX
        POW_26 = [1] * MX
        for i in range(1, MX):
            POW_25[i] = POW_25[i - 1] * 25
            POW_25[i] %= MOD
            POW_26[i] = POW_26[i - 1] * 26
            POW_26[i] %= MOD
        # 以上代码放在class外部可加速
        return POW_26[k] * POW_25[n - k] % MOD

    # 4127. 最大广告牌收益 (Maximum Billboard Revenue)
    def maxRevenue(
        self, positions: list[int], revenue: list[int], gap: int, boost: int
    ) -> int:

        @cache
        def dfs(i: int, j: int) -> int:
            if i < 0:
                return 0
            # 不选
            res = dfs(i - 1, j)

            # 选
            if j == 0 or j == 2:
                res = max(res, dfs(a[i], j) + revenue[i])
            if j == 0 or j == 1:
                res = max(res, dfs(a_2[i], j + 1) + revenue[i] * max(1, j * boost))
            return res

        n = len(positions)
        a = [-1] * n
        a_2 = [-1] * n
        j = 0
        j_2 = 0
        for i, p in enumerate(positions):
            while p - positions[j] >= gap:
                j += 1
            a[i] = j - 1
            while p - positions[j_2] >= gap * 2:
                j_2 += 1
            a_2[i] = j_2 - 1

        res = max(dfs(n - 1, 0), dfs(n - 1, 1))
        dfs.cache_clear()
        return res

    # 1201. 丑数 III (Ugly Number III)
    def nthUglyNumber(self, n: int, a: int, b: int, c: int) -> int:
        lcm_ab = lcm(a, b)
        lcm_bc = lcm(b, c)
        lcm_ac = lcm(a, c)
        lcm_abc = lcm(a, b, c)
        left = min(a, b, c)
        right = 20**9
        while left <= right:
            mid = left + ((right - left) >> 1)
            cnt = (
                mid // a
                + mid // b
                + mid // c
                - mid // lcm_ab
                - mid // lcm_bc
                - mid // lcm_ac
                + mid // lcm_abc
            )
            if cnt >= n:
                right = mid - 1
            else:
                left = mid + 1
        return right + 1

    # 1202. 交换字符串中的元素 (Smallest String With Swaps)
    def smallestStringWithSwaps(self, s: str, pairs: List[List[int]]) -> str:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def union(self, p1: int, p2: int):
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if r1 < r2:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1

        n = len(s)
        u = union(n)
        for x, y in pairs:
            u.union(x, y)
        d = defaultdict(list)
        for i in range(n):
            r = u.get_root(i)
            d[r].append(i)
        for _l in d.values():
            _l.sort(key=lambda o: s[o])
        res = []
        for i in range(n):
            r = u.get_root(i)
            _l = d[r]
            res.append(s[_l.pop(0)])
        return "".join(res)

    # 1203. 项目管理 (Sort Items by Groups Respecting Dependencies)
    def sortItems(
        self, n: int, m: int, group: List[int], beforeItems: List[List[int]]
    ) -> List[int]:
        def topo(g: List[List[int]], deg: List[int]) -> list:
            l = len(deg)
            q = deque()
            res = []
            for i, d in enumerate(deg):
                if d == 0:
                    q.append(i)
            while q:
                x = q.popleft()
                res.append(x)
                for nxt in g[x]:
                    deg[nxt] -= 1
                    if deg[nxt] == 0:
                        q.append(nxt)
            if len(res) != l:
                return []
            return res

        for i, g in enumerate(group):
            if g == -1:
                group[i] = m
                m += 1
        g_group = [[] for _ in range(m)]
        g_item = [[] for _ in range(n)]
        deg_group = [0] * m
        deg_item = [0] * n
        for cur_item, (cur_group, before) in enumerate(zip(group, beforeItems)):
            for before_item in before:
                before_group = group[before_item]
                if before_group != cur_group:
                    g_group[before_group].append(cur_group)
                    deg_group[cur_group] += 1
                g_item[before_item].append(cur_item)
                deg_item[cur_item] += 1
        list_group = topo(g_group, deg_group)
        if len(list_group) == 0:
            return []
        list_item = topo(g_item, deg_item)
        if len(list_item) == 0:
            return []
        res = []
        dic = defaultdict(list)
        for item in list_item:
            dic[group[item]].append(item)
        for g in list_group:
            res.extend(dic[g])
        return res

    # 4130. 获得糖果需要的时间 (Time Needed to Receive Candy)
    def candyDistribution(self, numAdults: int, numChildren: int) -> int:
        res = 0
        numChildren += 1
        while numChildren:
            _min = min(4, numAdults)
            numAdults -= _min
            add_ = 12 - _min

            numChildren = max(0, numChildren - add_)

            if numChildren == 0:
                return res
            res += 5
        return res

    # 4131. 解密消息 (Decrypt the Message)
    def decryptMessage(self, s: str) -> str:
        res = []
        for x in s.split(" "):
            if res:
                res.append(" ")
            id = x.index("#")
            shift = 26 - int(x[id + 1 :]) % 26
            for c in x[:id]:
                res.append((chr)((ord(c) - ord("a") + shift) % 26 + ord("a")))
        return "".join(res)

    # 4134. K 步数组模拟 (K-Step Array Simulation)
    def simulateArray(self, nums: list[int], k: int) -> list[int]:
        while k:
            update = nums.copy()
            for i, x in enumerate(nums):
                add_ = 0
                if i + 1 < len(nums) and x <= nums[i + 1]:
                    add_ -= 1
                if i - 1 >= 0 and nums[i - 1] < x:
                    add_ += 1
                update[i] = x + add_
            nums = update
            k -= 1
        return nums

    # 4135. 到达目标单元格的最少步数 (Minimum Steps to Target Cell)
    def minStepsToTarget(self, grid: list[list[int]], target: list[int]) -> int:
        m, n = len(grid), len(grid[0])
        q = deque()
        dis = [[-1] * n for _ in range(m)]
        dis[target[0]][target[1]] = 0
        dirs = (-1, 0), (0, 1), (1, 0), (0, -1)
        q.append((target[0], target[1]))
        while q:
            x, y = q.popleft()
            step = dis[x][y]
            for i, (dx, dy) in enumerate(dirs):
                open = (grid[x][y] >> i) & 1
                if open:
                    nx = x + dx
                    ny = y + dy
                    if not (0 <= nx < m and 0 <= ny < n):
                        return step + 1
                    if dis[nx][ny] == -1:
                        dis[nx][ny] = step + 1
                        q.append((nx, ny))
        return -1

    # 2256. 最小平均差 (Minimum Average Difference)
    def minimumAverageDifference(self, nums: List[int]) -> int:
        d = inf
        res = -1
        suf = sum(nums)
        pre = 0
        for i, x in enumerate(nums):
            pre += x
            suf -= x
            a0 = pre // (i + 1)
            a1 = suf // (len(nums) - i - 1) if len(nums) - i - 1 else 0
            if abs(a0 - a1) < d:
                d = abs(a0 - a1)
                res = i
        return res

    # 4136. 使数组变为回文数组的最少操作次数 ( Minimum Operations to Make Array Palindromic)
    def minOperations(self, nums: list[int]) -> int:
        class union:
            def __init__(self, n: int):
                self.parent = [i for i in range(n)]
                self.rank = [1] * n
                self.size = n

            def get_root(self, p: int) -> int:
                if self.parent[p] == p:
                    return p
                self.parent[p] = self.get_root(self.parent[p])
                return self.parent[p]

            def union(self, p1: int, p2: int):
                r1 = self.get_root(p1)
                r2 = self.get_root(p2)
                if r1 == r2:
                    return
                if r1 < r2:
                    self.parent[r1] = r2
                else:
                    self.parent[r2] = r1
                    if self.rank[r1] == self.rank[r2]:
                        self.rank[r2] += 1
                self.size -= 1

            def get_size(self) -> int:
                return self.size

        id = 0
        d = defaultdict(int)
        for i in range(len(nums) // 2):
            x1 = nums[i]
            x2 = nums[len(nums) - i - 1]
            if x1 != x2:
                if x1 not in d:
                    d[x1] = id
                    id += 1
                if x2 not in d:
                    d[x2] = id
                    id += 1
        u = union(id)
        for i in range(len(nums) // 2):
            x1 = nums[i]
            x2 = nums[len(nums) - i - 1]
            if x1 != x2:
                u.union(d[x1], d[x2])
        return id - u.get_size()

    # 4132. 重新排列有效前缀和 (Valid Prefix Sum Rearrangement)
    def rearrangeArray(self, nums: list[int], k: int) -> list[int]:
        nums.sort()
        n = len(nums)
        s = 0
        for i, x in enumerate(nums):
            s += x
            if s < k:
                continue
            if s == k:
                if i == n - 1 or nums[0] == nums[n - 1]:
                    return []
                if nums[i] == nums[-1]:
                    nums[i], nums[0] = nums[0], nums[i]
                nums[i], nums[-1] = nums[-1], nums[i]
            break
        return nums

    # 4132. 重新排列有效前缀和 (Valid Prefix Sum Rearrangement)
    def rearrangeArray(self, nums: list[int], k: int) -> list[int]:
        n = len(nums)
        min_i = nums.index(min(nums))
        nums[min_i], nums[0] = nums[0], nums[min_i]

        max_i = nums.index(max(nums))
        nums[max_i], nums[-1] = nums[-1], nums[max_i]

        s = 0
        for i, x in enumerate(nums):
            s += x
            if s < k:
                continue
            if s == k:
                if i == n - 1 or nums[0] == nums[n - 1]:
                    return []
                if nums[i] == nums[-1]:
                    nums[i], nums[0] = nums[0], nums[i]
                nums[i], nums[-1] = nums[-1], nums[i]
            break

    # 2301. 替换字符后匹配 (Match Substring After Replacement)
    def matchReplacement(self, s: str, sub: str, mappings: list[list[str]]) -> bool:
        def check(start: int) -> bool:
            return all(x == y or x in d[y] for x, y in zip(s[start:], sub[1:]))

        d = defaultdict(set)
        for k, v in mappings:
            d[k].add(v)
        n, m = len(s), len(sub)
        return any(
            (x == sub[0] or x in d[sub[0]]) and check(i + 1)
            for i, x in enumerate(s[: n - m + 1])
        )

    # 2295. 替换数组中的元素 (Replace Elements in an Array)
    def arrayChange(self, nums: list[int], operations: list[list[int]]) -> list[int]:
        d = defaultdict(int)
        for i, x in enumerate(nums):
            d[x] = i
        for x, y in operations:
            id = d[x]
            del d[x]
            d[y] = id
        res = [0] * len(nums)
        for k, v in d.items():
            res[v] = k
        return res

    # 1844. 将所有数字用字符替换 (Replace All Digits with Characters)
    def replaceDigits(self, s: str) -> str:
        res = []
        for i, x in enumerate(s):
            if x.isdigit():
                res.append((chr)(ord(s[i - 1]) + int(x)))
            else:
                res.append(x)
        return "".join(res)

    # 4139. 质数差的最长子序列 I (Longest Subsequence With Prime Differences I)
    def longestGoodSubsequence(self, nums: list[int]) -> int:
        return (len(nums) + 1) // 2

    # 4140. 统计数位和相等且满足下标间距的数对 (Count Pairs With Equal Digit Sum and Index Gap)
    def countPairs(self, nums: list[int], d: int) -> int:
        dic = defaultdict(list)
        for i, x in enumerate(nums):
            s = 0
            while x:
                x, m = divmod(x, 10)
                s += m
            dic[s].append(i)
        res = 0
        for _l in dic.values():
            j = 0
            for x in _l:
                while x - _l[j] >= d:
                    j += 1
                res += j
        return res

    # 4141. 质数差的最长子序列 II (Longest Subsequence With Prime Differences II)
    def longestGoodSubsequence(self, nums: list[int]) -> int:
        @cache
        def dfs(i: int, j: int) -> int:
            if i == n:
                return 0
            res = dfs(i + 1, j)
            if j == -1 or is_prime[abs(nums[j] - nums[i])]:
                res = max(res, dfs(i + 1, i) + 1)
            return res
        n = len(nums)
        # 把下面代码放在class外部可通过
        MX = 10**7
        is_prime = [True] * MX
        is_prime[0] = is_prime[1] = False
        for i in range(2, MX):
            if is_prime[i]:
                for j in range(i * i, MX, i):
                    is_prime[j] = False
        # 把上面代码放在class外部可通过
        res = dfs(0, -1)
        dfs.cache_clear()
        return res

    # 4142. 最小平衡分割点 (Smallest Balanced Split Queries)
    def balancedSplits(self, s: str, queries: list[str]) -> list[int]:
        @cache #最多仅有26*26种可能，但最多会查询10**5次，加缓存可避免重复运算
        def check(w: int) -> int:
            left = 0
            right = n - 1
            while left <= right:
                mid = left + ((right - left) >> 1)
                if (pre[mid] & w).bit_count() >= (suf[mid + 1] & w).bit_count():
                    right = mid - 1
                else:
                    left = mid + 1
            if right + 1 < n and (pre[right + 1] & w).bit_count() == (suf[right + 2] & w).bit_count():
                return right + 1
            return -1
        n = len(s)
        pre = [0] * n
        _mask = 0
        for i, x in enumerate(s):
            _mask |= 1 << (ord(x) - ord('a'))
            pre[i] = _mask
        suf = [0] * (n + 1)
        _mask = 0
        for i in range(n - 1, -1, -1):
            _mask |= 1 << (ord(s[i]) - ord('a'))
            suf[i] = _mask
        res = []
        for l, r in queries:
            lw = (1 << (ord(r) - ord('a') + 1)) - 1
            rw = (1 << (ord(l) - ord('a'))) - 1
            w = lw ^ rw
            res.append(check(w))
        return res

    # 1992. 找到所有的农场组 (Find All Groups of Farmland)
    def findFarmland(self, land: list[list[int]]) -> list[list[int]]:
        def dfs(i: int, j: int) -> list[int]:
            land[i][j] = 0
            mx_i, mx_j = i, j
            if i + 1 < m and land[i + 1][j] == 1:
                mx_i = dfs(i + 1, j)[0]
            if j + 1 < n and land[i][j + 1] == 1:
                mx_j = dfs(i, j + 1)[1]
            return (mx_i, mx_j)
        m, n = len(land), len(land[0])
        res = []
        for i, row in enumerate(land):
            for j, x in enumerate(row):
                if x == 1:
                    cur = dfs(i, j)
                    res.append((i, j, cur[0], cur[1]))
        return res

    # 3872. 替换最多一个元素后的最长等差子数组 (Longest Arithmetic Sequence After Changing At Most One Element)
    def longestArithmetic(self, nums: List[int]) -> int:
        n = len(nums)
        if n <= 3:
            return n
        pre = [0] * n
        for i in range(n):
            if i <= 1:
                pre[i] = i + 1
            elif nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2]:
                pre[i] = pre[i - 1] + 1
            else:
                pre[i] = 2
        if pre[-1] == n:
            return n
        suf = [0] * n
        for i in range(n - 1, -1, -1):
            if i >= n - 2:
                suf[i] = n - i
            elif nums[i + 2] - nums[i + 1] == nums[i + 1] - nums[i]:
                suf[i] = suf[i + 1] + 1
            else:
                suf[i] = 2
        res = 0
        for i in range(n):
            res = max(res, pre[i] + 1, suf[i] + 1)
            if i == 0 or i == n - 1:
                continue
            d2 = nums[i + 1] - nums[i - 1]
            if d2 % 2:
                continue
            ok_left = i > 1 and nums[i - 1] - nums[i - 2] == d2 // 2
            ok_right = i < n - 2 and nums[i + 2] - nums[i + 1] == d2 // 2
            if ok_left and ok_right:
                res = max(res, pre[i - 1] + suf[i + 1] + 1)
            elif ok_left:
                res = max(res, pre[i - 1] + 2)
            elif ok_right:
                res = max(res, suf[i + 1] + 2)
        return res

    # 1961. 检查字符串是否为数组前缀 (Check If String Is a Prefix of Array)
    def isPrefixString(self, s: str, words: list[str]) -> bool:
        i, j = 0, 0
        n, m = len(s), len(words)
        while i < n and j < m:
            word = words[j]
            k = 0
            while i < n and k < len(word):
                if s[i] != word[k]:
                    return False
                i += 1
                k += 1
            if i == n:
                return k == len(word)
            j += 1
        return i == n

    # 4144. 子数组极值比之和 I (Sum of Subarray Extremum Ratios I)
    def extremumRatioSum(self, nums: list[int]) -> float:
        n = len(nums)
        res = 0
        for i in range(n):
            mx, mn = 0, inf
            for j in range(i, n):
                mx = max(mx, nums[j])
                mn = min(mn, nums[j])
                res += mx / mn
        return res

    # 4145. 统计恰好两端等值子数组数目 (Count Subarrays With Exactly Two Equal Endpoints)
    def countSubarrays(self, nums: list[int]) -> int:
        s = set()
        res = 0
        for x in nums:
            if x in s:
                res += 1
            s.add(x)
        return res

    # 4148. 字符总分 (Total Character Score)
    def calculateScore(self, word: str, chars: str, limits: list[int]) -> int:
        cnts = Counter(word)
        return sum(min(t, cnts[c]) for c, t in zip(chars, limits))

    # 4149. 子数组极值比之和 III (Sum of Subarray Extremum Ratios III)
    def extremumRatioSum(self, nums: list[int]) -> int:
        res = pre = cnt = 0
        for x in nums:
            if x != pre:
                pre = x
                cnt = 0
            cnt += 1
            res += cnt
        return res

    # def countGoodArrays(self, nums: list[int]) -> int:
    #     @cache
    #     def dfs(i: int, j: int) -> int:
    #         if i == n:
    #             return 1
    #         res = 0
    #         for k in range(max(1, j - 1), min(j + 2, nums[i] + 1)):
    #             res += dfs(i + 1, k)
    #         return res % MOD
    #     n = len(nums)
    #     MOD = 10**9 + 7
    #     res = sum(dfs(1, x) for x in range(1, nums[0] + 1)) % MOD
    #     dfs.cache_clear()
    #     return res

        

    # 4146. 切换和衰减惩罚下的最大得分 I (Maximum Score With Switching and Decay Penalties I)
    # def maxScore(self, events: list[list[int]], transitionCost: list[list[int]], decay: list[int]) -> int:
    #     @cache
    #     def dfs(i: int, j: int, k: int) -> int:
    #         if i == n:
    #             return 0
    #         res = -inf
    #         for nxt_s in range(3):
    #             if nxt_s != j:
    #                 res = max(res, dfs(i + 1, nxt_s, 1) + events[i][nxt_s] - transitionCost[j][nxt_s])

    #         if decay[j]:
    #             res = max(res, dfs(i + 1, j, k + 1) + events[i][j] - decay[j] * k)
    #         return res
    #     n = len(events)
    #     # dfs(i, j, k) i：位置, j：上一个状态, k：连续在j状态的个数
    #     res = max(dfs(1, s, 1) + events[0][s] for s in range(3))
    #     dfs.cache_clear()
    #     return res

    # def possiblyEquals(self, s1: str, s2: str) -> bool:
    #     def dfs(i: int, j: int) -> bool:
    #         def check(_j: int, _sum: int) -> int:
    #             if _sum == 0:
    #                 return _j
    #             if _j == n2:
    #                 return -1
    #             if s2[_j].isalpha():
    #                 return check(_j + 1, _sum - 1)
    #             _k = _j
    #             _ss = 0
    #             while _k < len(s2) and s2[_k].isdigit():
    #                 _ss = _ss * 10 + int(s2[_k])
    #                 if _ss > _sum:
    #                     return -1
    #                 res = check(_k + 1, _sum - _ss)
    #                 if res != -1:
    #                     return res
    #                 _k += 1
    #             return -1

    #         def check2(_i: int, _sum: int) -> int:
    #             if _sum == 0:
    #                 return _i
    #             if _i == n1:
    #                 return -1
    #             if s1[_i].isalpha():
    #                 return check2(_i + 1, _sum - 1)
    #             _k = _i
    #             _ss = 0
    #             while _k < len(s1) and s1[_k].isdigit():
    #                 _ss = _ss * 10 + int(s1[_k])
    #                 if _ss > _sum:
    #                     return -1
    #                 res = check2(_k + 1, _sum - _ss)
    #                 if res != -1:
    #                     return res
    #                 _k += 1
    #             return -1
    #         if i >= n1 or j >= n2:
    #             return i == n1 and j == n2
    #         if s1[i].isalpha() and s2[j].isalpha():
    #             return s1[i] == s2[j] and dfs(i + 1, j + 1)
    #         if s1[i].isdigit():
    #             k1 = i
    #             _s = 0
    #             while k1 < n1 and s1[k1].isdigit():
    #                 _s = _s * 10 + int(s1[k1])
    #                 k = check(j, _s)
    #                 if k != -1 and dfs(k1 + 1, k):
    #                     return True
    #                 k1 += 1
    #         if s2[j].isdigit():
    #             k2 = j
    #             _s = 0
    #             while k2 < n2 and s2[k2].isdigit():
    #                 _s = _s * 10 + int(s2[k2])
    #                 k = check2(i, _s)
    #                 if k != -1 and dfs(k, k2 + 1):
    #                     return True
    #                 k2 += 1
    #         return False
    #     n1, n2 = len(s1), len(s2)
    #     return dfs(0, 0)
        

