import java.math.BigInteger;
import java.sql.Time;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedList;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.PriorityQueue;
import java.util.Queue;
import java.util.Set;
import java.util.Stack;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import javax.sound.midi.Sequence;

@SuppressWarnings("unchecked")
public class Leetcode_11 {
    public static void main(String[] args) {
    }

    public class ListNode {
        public int val;
        public ListNode next;

        public ListNode(int val) {
            this.val = val;
        }

        public ListNode(int val, ListNode next) {
            this.val = val;
            this.next = next;
        }

    }

    public class TreeNode {
        int val;
        TreeNode left;
        TreeNode right;

        TreeNode() {
        }

        TreeNode(int val) {
            this.val = val;
        }

        TreeNode(int val, TreeNode left, TreeNode right) {
            this.val = val;
            this.left = left;
            this.right = right;
        }
    }

    class Node {
        public int val;
        public Node left;
        public Node right;
        public Node parent;
    }

    class Node2 {
        public int val;
        public Node2 prev;
        public Node2 next;
    }

    // 3919. 在下标间移动的最小代价 (Minimum Cost to Move Between Indices)
    public int[] minCost(int[] nums, int[][] queries) {
        int n = nums.length;
        int[] sumL = new int[n]; // sumL[i] 等于从 i 移动到 0 的代价和
        int[] sumR = new int[n]; // sumR[i] 等于从 0 移动到 i 的代价和
        for (int i = 1, cost; i < n; i++) {
            // 往左走 i -> i-1
            if (i < n - 1 && nums[i] - nums[i - 1] > nums[i + 1] - nums[i]) { // closest(i) = i+1
                cost = nums[i] - nums[i - 1]; // 只能用方式一往左走
            } else {
                cost = 1;
            }
            sumL[i] = sumL[i - 1] + cost;

            // 往右走 i-1 -> i
            if (i > 1 && nums[i - 1] - nums[i - 2] <= nums[i] - nums[i - 1]) { // closest(i-1) = i-2
                cost = nums[i] - nums[i - 1]; // 只能用方式一往右走
            } else {
                cost = 1;
            }
            sumR[i] = sumR[i - 1] + cost;
        }

        int[] ans = new int[queries.length];
        for (int i = 0; i < queries.length; i++) {
            int l = queries[i][0];
            int r = queries[i][1];
            if (l < r) {
                // cost(0 -> r) - cost(0 -> l) = cost(l -> r)
                ans[i] = sumR[r] - sumR[l];
            } else {
                // cost(l -> 0) - cost(r -> 0) = cost(l -> r)
                ans[i] = sumL[l] - sumL[r];
            }
        }
        return ans;

    }

    // 3921. 分数验证器 (Score Validator)
    public int[] scoreValidator(String[] events) {
        int score = 0;
        int counter = 0;
        for (String e : events) {
            if ("W".equals(e)) {
                if (++counter == 10) {
                    break;
                }
            } else {
                if (e.length() == 1) {
                    score += Integer.parseInt(e);
                } else {
                    ++score;
                }
            }
        }
        return new int[] { score, counter };

    }

    // 3922. 使二进制字符串连贯的最少翻转次数 (Minimum Flips to Make Binary String Coherent)
    public int minFlips(String s) {
        int cnt1 = 0;
        for (char c : s.toCharArray()) {
            cnt1 += c - '0';
        }
        int n = s.length();
        // 都是1或都是0
        int res = Math.min(cnt1, n - cnt1);
        // 既有1也有0的情况，若首尾都是1，则吧中间的都变成0
        // 否则需要整个字符串只保留1个1
        return Math.min(res, Math.max(0, cnt1 - 1 - (s.charAt(0) == '1' && s.charAt(n - 1) == '1' ? 1 : 0)));
    }

    // 3925. 连接逆序数组 (Concatenate Array With Reverse)
    public int[] concatWithReverse(int[] nums) {
        int n = nums.length;
        int[] res = new int[n * 2];
        for (int i = 0; i < n; ++i) {
            res[i] = nums[i];
            res[i + n] = nums[n - i - 1];
        }
        return res;

    }

    // 3926. 有效单词计数 (Count Valid Word Occurrences)
    public int[] countWordOccurrences(String[] chunks, String[] queries) {
        char[] s = String.join("", chunks).toCharArray();
        int n = s.length;
        Map<String, Integer> cnt = new HashMap<>();

        for (int i = 0; i < n; i++) {
            if (s[i] == ' ' || s[i] == '-') {
                continue;
            }
            int start = i;
            // 遇到 ' ' 或者 "--" 或者 "- " 时，跳出循环
            while (i < n && s[i] != ' ' && (s[i] != '-' || i < n - 1 && s[i + 1] != '-' && s[i + 1] != ' ')) {
                i++;
            }
            String word = new String(s, start, i - start);
            cnt.merge(word, 1, Integer::sum); // cnt[word]++
        }

        int[] ans = new int[queries.length];
        for (int i = 0; i < queries.length; i++) {
            ans[i] = cnt.getOrDefault(queries[i], 0);
        }
        return ans;
    }

    // 3927. 可整除替换后的数组最小元素和 (Minimize Array Sum Using Divisible Replacements)
    public long minArraySum(int[] nums) {
        long res = 0L;
        Map<Integer, Integer> cnts = new HashMap<>();
        for (int x : nums) {
            if (x == 1) {
                return nums.length;
            }
            cnts.merge(x, 1, Integer::sum);
        }
        int MX = (int) (1e5 + 1);
        boolean[] isPrime = new boolean[MX];
        Arrays.fill(isPrime, true);
        for (int i = 2; i < MX; ++i) {
            if (isPrime[i]) {
                for (long j = (long) i * i; j < MX; j += i) {
                    isPrime[(int) j] = false;
                }
            }
        }
        search: for (Map.Entry<Integer, Integer> entry : cnts.entrySet()) {
            int x = entry.getKey();
            int c = entry.getValue();
            if (isPrime[x]) {
                res += (long) x * c;
            } else {
                int min = Integer.MAX_VALUE;
                for (int i = 2; i <= Math.sqrt(x); ++i) {
                    if (x % i == 0) {
                        if (cnts.containsKey(i)) {
                            res += (long) i * c;
                            continue search;
                        }
                        if (cnts.containsKey(x / i)) {
                            min = Math.min(min, x / i);
                        }
                    }
                }
                if (min == Integer.MAX_VALUE) {
                    res += (long) x * c;
                } else {
                    res += (long) min * c;
                }
            }
        }
        return res;

    }

    // 3924. 有限重边的最小阈值路径 (Minimum Threshold Path With Limited Heavy Edges)
    public int minimumThreshold(int n, int[][] edges, int source, int target, int k) {
        if (source == target) {
            return 0;
        }
        List<int[]>[] g = new ArrayList[n];
        int mx = 0;
        Arrays.setAll(g, o -> new ArrayList<>());
        for (int[] e : edges) {
            g[e[0]].add(new int[] { e[1], e[2] });
            g[e[1]].add(new int[] { e[0], e[2] });
            mx = Math.max(mx, e[2]);
        }
        int left = 0;
        int right = mx;
        while (left <= right) {
            int mid = left + ((right - left) >> 1);
            if (check3924(mid, n, source, target, k, g)) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        return right + 1 > mx ? -1 : right + 1;
    }

    private boolean check3924(int limit, int n, int source, int target, int k, List<int[]>[] g) {
        int[] dis = new int[n];
        Arrays.fill(dis, k + 1);
        dis[source] = 0;
        Queue<int[]> q = new PriorityQueue<>(new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                return Integer.compare(o1[0], o2[0]);
            }

        });
        q.offer(new int[] { 0, source });
        while (!q.isEmpty()) {
            int[] cur = q.poll();
            int d = cur[0];
            int x = cur[1];
            if (x == target) {
                return true;
            }
            for (int[] nxt : g[x]) {
                int y = nxt[0];
                int w = nxt[1];
                int dx = w > limit ? 1 : 0;
                if (d + dx < dis[y]) {
                    dis[y] = d + dx;
                    q.offer(new int[] { d + dx, y });
                }
            }
        }
        return false;
    }

    // 3923. 得到目标点的最少代数 (Minimum Generations to Target Point)
    private record Group3923(int x, int y, int z) {
    }

    public int minGenerations(int[][] points, int[] target) {
        Set<Group3923> cur = new HashSet<>();
        for (int[] p : points) {
            cur.add(new Group3923(p[0], p[1], p[2]));
        }
        Group3923 tar = new Group3923(target[0], target[1], target[2]);
        int res = 0;
        while (true) {
            if (cur.contains(tar)) {
                return res;
            }
            Set<Group3923> nxt = new HashSet<>();
            for (Group3923 g : cur) {
                nxt.add(g);
            }
            for (Group3923 g0 : cur) {
                for (Group3923 g1 : cur) {
                    nxt.add(new Group3923((g0.x + g1.x) / 2, (g0.y + g1.y) / 2, (g0.z + g1.z) / 2));
                }
            }
            if (cur.size() == nxt.size()) {
                return -1;
            }
            ++res;
            cur = nxt;
        }
    }

    // 3928. 购买苹果的最低成本 II (Minimum Cost to Buy Apples II)
    public int[] minCost(int n, int[] prices, int[][] roads) {
        List<int[]>[] g = new ArrayList[n];
        Arrays.setAll(g, o -> new ArrayList<>());
        for (int[] r : roads) {
            g[r[0]].add(new int[] { r[1], r[2], r[3] });
            g[r[1]].add(new int[] { r[0], r[2], r[3] });
        }
        // dis0[i][j] : 从i到j 不携带苹果，的最小值
        int[][] dis0 = new int[n][n];
        // dis1[i][j] : 从i到j 携带苹果，的最小值
        int[][] dis1 = new int[n][n];
        for (int i = 0; i < n; ++i) {
            dis0[i] = cal3928(i, g, false, prices);
            dis1[i] = cal3928(i, g, true, prices);
        }
        int[] res = new int[n];
        Arrays.fill(res, Integer.MAX_VALUE);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                res[i] = (int) Math.min(res[i], (long) dis0[i][j] + dis1[j][i] + prices[j]);
            }
        }
        return res;

    }

    private int[] cal3928(int start, List<int[]>[] g, boolean carryApple, int[] prices) {
        int[] dis = new int[g.length];
        Arrays.fill(dis, carryApple ? Integer.MAX_VALUE : prices[start]);
        dis[start] = 0;
        Queue<int[]> q = new PriorityQueue<>(new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                return Integer.compare(o1[0], o2[0]);
            }

        });
        q.offer(new int[] { 0, start });
        while (!q.isEmpty()) {
            int[] cur = q.poll();
            int d = cur[0];
            int x = cur[1];
            if (d > dis[x]) {
                continue;
            }
            for (int[] nxt : g[x]) {
                int y = nxt[0];
                int cost = nxt[1];
                int tax = nxt[2];
                long dx = carryApple ? (long) cost * tax : cost;
                if (d + dx < dis[y]) {
                    dis[y] = (int) (d + dx);
                    q.offer(new int[] { (int) (d + dx), y });
                }
            }
        }
        return dis;
    }

    // 3931. 检查相邻数字差 (Check Adjacent Digit Differences)
    public boolean isAdjacentDiffAtMostTwo(String s) {
        for (int i = 1; i < s.length(); ++i) {
            if (Math.abs(s.charAt(i) - s.charAt(i - 1)) > 2) {
                return false;
            }
        }
        return true;

    }

    // 3932. 统计区间内的完全 K 次幂数量 (Count K-th Roots in a Range)
    public int countKthRoots(int l, int r, int k) {
        if (k == 1) {
            return r - l + 1;
        }
        int res = 0;
        int x = 0;
        while (true) {
            long y = (long) Math.pow(x, k);
            if (y > r) {
                break;
            }
            if (y >= l) {
                ++res;
            }
            ++x;
        }
        return res;

    }

    // 3933. 矩阵中的局部最大值 II (Largest Local Values in a Matrix II)
    public int countLocalMaximums(int[][] matrix) {
        int m = matrix.length;
        int n = matrix[0].length;
        Map<Integer, List<int[]>> map = new HashMap<>();
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                map.computeIfAbsent(matrix[i][j], o -> new ArrayList<>()).add(new int[] { i, j });
            }
        }
        map.remove(0);
        int res = 0;
        for (Map.Entry<Integer, List<int[]>> entry : map.entrySet()) {
            res += check3933(matrix, entry.getKey(), entry.getValue());
        }
        return res;

    }

    private int check3933(int[][] matrix, int x, List<int[]> list) {
        int m = matrix.length;
        int n = matrix[0].length;
        int[][] pre = new int[m + 1][n + 1];
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                pre[i + 1][j + 1] = pre[i + 1][j] + pre[i][j + 1] - pre[i][j] + (matrix[i][j] > x ? 1 : 0);
            }
        }
        int res = 0;
        for (int[] p : list) {
            int i = p[0];
            int j = p[1];
            int x1 = Math.min(m, i + x + 1);
            int y1 = Math.min(n, j + x + 1);
            int x0 = Math.max(0, i - x);
            int y0 = Math.max(0, j - x);
            int cnt = pre[x1][y1] - pre[x1][y0] - pre[x0][y1] + pre[x0][y0];
            if (i - x >= 0 && j - x >= 0) {
                cnt -= matrix[i - x][j - x] > x ? 1 : 0;
            }
            if (i - x >= 0 && j + x < n) {
                cnt -= matrix[i - x][j + x] > x ? 1 : 0;
            }
            if (i + x < m && j - x >= 0) {
                cnt -= matrix[i + x][j - x] > x ? 1 : 0;
            }
            if (i + x < m && j + x < n) {
                cnt -= matrix[i + x][j + x] > x ? 1 : 0;
            }
            if (cnt == 0) {
                ++res;
            }

        }
        return res;
    }

    // 3934. 最短唯一子数组 (Smallest Unique Subarray) --滚动哈希
    public int smallestUniqueSubarray(int[] nums) {
        int n = nums.length;
        int left = 1;
        int right = n;
        while (left <= right) {
            int mid = left + ((right - left) >> 1);
            if (hasUniqueSubarray3934(nums, mid)) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        return right + 1;

    }

    public boolean hasUniqueSubarray3934(int[] arr, int k) {
        int n = arr.length;
        final long BASE = 131L;
        final long MOD = (1L << 61) - 1; // 梅森素数

        // 预计算 BASE^k mod MOD
        long power = modPow3934(BASE, k);

        // 计算第一个窗口的哈希值
        long h = 0;
        for (int i = 0; i < k; i++) {
            h = modMul3934(h, BASE);
            h = (h + arr[i]) % MOD;
        }

        Map<Long, Integer> count = new HashMap<>();
        count.put(h, 1);

        // 滑动窗口
        for (int i = 1; i <= n - k; i++) {
            // 滚出左边元素，滚入右边元素
            long left = modMul3934(arr[i - 1], power);
            h = modMul3934(h, BASE);
            h = ((h - left + arr[i + k - 1] + MOD) % MOD + MOD) % MOD;
            count.merge(h, 1, Integer::sum);
        }

        // 检查是否存在只出现一次的子数组
        for (int v : count.values()) {
            if (v == 1)
                return true;
        }
        return false;
    }

    /** 模乘：防止 long 溢出，使用 128 位分段乘法 */
    /** 梅森素数专用快速模乘，彻底安全 */
    private static final long MOD3934 = (1L << 61) - 1;

    private long modMul3934(long a, long b) {
        // Java 9+ 提供无符号128位乘法的高64位

        long hi = Math.multiplyHigh(a, b);
        long lo = a * b; // 低64位（自动截断）

        // 128位数 hi:lo 对 2^61-1 取模
        // 利用 2^61 ≡ 1，所以 x * 2^61k ≡ x
        // hi:lo = hi * 2^64 + lo
        // 2^64 = 2^3 * 2^61 ≡ 2^3 = 8
        // 所以 hi * 2^64 ≡ hi * 8
        // 最终 = (hi * 8 + lo) mod (2^61-1)
        //
        // 但 hi*8 + lo 仍可能 > 2^64，需再次折叠
        // hi < 2^64, hi*8 < 2^67, 取高3位折叠
        long result = (hi << 3 | lo >>> 61) + (lo & MOD3934);
        if (result >= MOD3934)
            result -= MOD3934;
        return result;
    }

    private long modPow3934(long base, long exp) {
        long result = 1L;
        base %= MOD3934;
        while (exp > 0) {
            if ((exp & 1) == 1)
                result = modMul3934(result, base);
            base = modMul3934(base, base);
            exp >>= 1;
        }
        return result;
    }

    // 3936. 将 0 移到末尾的最少交换次数 (Minimum Swaps to Move Zeros to End)
    public int minimumSwaps(int[] nums) {
        int n = nums.length;
        int left = 0;
        int right = n - 1;
        int res = 0;
        while (left < right) {
            while (left < right && nums[left] != 0) {
                ++left;
            }
            while (left < right && nums[right] == 0) {
                --right;
            }
            if (left < right) {
                ++left;
                --right;
                ++res;
            }
        }
        return res;

    }

    // 3937. 使数组变为模交替数组的最少操作次数 I (Minimum Operations to Make Array Modulo
    // Alternating I)
    public int minOperations(int[] nums, int k) {
        List<Integer> s0 = check3937(nums, 0, k);
        List<Integer> s1 = check3937(nums, 1, k);
        if (s0.get(1) != s1.get(1)) {
            return s0.get(0) + s1.get(0);
        }
        return Math.min(s0.get(0) + s1.get(2), s0.get(2) + s1.get(0));
    }

    private List<Integer> check3937(int[] nums, int start, int k) {
        int s0 = Integer.MAX_VALUE;
        int x0 = Integer.MAX_VALUE;
        int s1 = Integer.MAX_VALUE;
        for (int x = 0; x < k; ++x) {
            int s = 0;
            for (int i = start; i < nums.length; i += 2) {
                int v = nums[i] % k;
                int d = Math.abs(v - x);
                s += Math.min(d, k - d);
            }
            if (s <= s0) {
                s1 = s0;
                s0 = s;
                x0 = x;
            } else if (s <= s1) {
                s1 = s;
            }
        }
        return List.of(s0, x0, s1);
    }

    // 3938. 矩阵中最大共享路径和 (Maximum Path Intersection Sum in a Grid)
    public int maxScore(int[][] grid) {
        return Math.max(check3938(grid), check3938(rotate3938(grid)));
    }

    private int[][] rotate3938(int[][] a) {
        int m = a.length;
        int n = a[0].length;
        int[][] res = new int[n][m];
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                res[j][i] = a[i][j];
            }
        }
        return res;
    }

    private int check3938(int[][] a) {
        int m = a.length;
        int n = a[0].length;
        int res = Integer.MIN_VALUE;
        for (int i = 1; i < m - 1; ++i) {
            for (int j = 1; j < n - 1; ++j) {
                res = Math.max(res, a[i][j]);
            }
        }

        for (int[] row : a) {
            int s0 = 0;
            int s1 = 0;
            int pre = 0;
            int min_s1 = Integer.MAX_VALUE / 2;
            for (int x : row) {
                pre += x;
                res = Math.max(res, pre - min_s1);
                s1 = s0;
                s0 = pre;
                min_s1 = Math.min(min_s1, s1);
            }
        }
        return res;
    }

    // 3940. 限制有序数组中的元素出现次数 (Limit Occurrences in Sorted Array)
    public int[] limitOccurrences(int[] nums, int k) {
        int pre = -1;
        int cnt = 0;
        List<Integer> res = new ArrayList<>();
        for (int x : nums) {
            if (pre != x) {
                cnt = 0;
                pre = x;
            }
            if (cnt++ < k) {
                res.add(x);
            }
        }
        return res.stream().mapToInt(i -> i).toArray();

    }

    // 3941. 密码强度 (Password Strength)
    public int passwordStrength(String password) {
        Set<Character> s = new HashSet<>();
        for (char c : password.toCharArray()) {
            s.add(c);
        }
        int res = 0;
        for (char c : s) {
            if (c >= '0' && c <= '9') {
                res += 3;
            } else if (c >= 'a' && c <= 'z') {
                ++res;
            } else if (c >= 'A' && c <= 'Z') {
                res += 2;
            } else {
                res += 5;
            }
        }
        return res;

    }

    // 3945. 计算数字频率得分 (Digit Frequency Score)
    public int digitFrequencyScore(int n) {
        int[] cnts = new int[10];
        for (; n > 0; n /= 10) {
            ++cnts[n % 10];
        }
        int res = 0;
        for (int i = 0; i < 10; ++i) {
            res += i * cnts[i];
        }
        return res;

    }

    // 3946. 购买最多物品数目 I (Maximum Number of Items From Sale I)
    private int[][] memo3946;
    private int[][] items3946;
    private int[] cnts3946;

    public int maximumSaleItems(int[][] items, int budget) {
        int n = items.length;
        this.cnts3946 = new int[n];
        int minPrice = Integer.MAX_VALUE;
        for (int i = 0; i < n; ++i) {
            minPrice = Math.min(minPrice, items[i][1]);
            for (int j = 0; j < n; ++j) {
                if (i != j && items[j][0] % items[i][0] == 0) {
                    ++cnts3946[i];
                }
            }
        }
        this.memo3946 = new int[n][budget + 1];
        this.items3946 = items;
        for (int i = 0; i < n; ++i) {
            Arrays.fill(memo3946[i], -1);
        }
        int res = 0;
        for (int i = 1; i <= budget; ++i) {
            res = Math.max(res, dfs3946(n - 1, i) + (budget - i) / minPrice);
        }
        return res;

    }

    private int dfs3946(int i, int j) {
        if (i < 0) {
            return 0;
        }
        if (memo3946[i][j] != -1) {
            return memo3946[i][j];
        }
        int res = dfs3946(i - 1, j);
        if (j >= items3946[i][1]) {
            res = Math.max(res, dfs3946(i - 1, j - items3946[i][1]) + 1 + cnts3946[i]);
        }
        return memo3946[i][j] = res;
    }

    // 3950. 恰好一对连续置位 (Exactly One Consecutive Set Bits Pair)
    public boolean consecutiveSetBits(int n) {
        int s = n & (n >> 1);
        return Integer.bitCount(s) == 1;

    }

    // 3951. 维持亮度的最小总能量 (Minimum Energy to Maintain Brightness)
    public long minEnergy(int n, int brightness, int[][] intervals) {
        Arrays.sort(intervals, new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                return Integer.compare(o1[0], o2[0]);
            }

        });
        int i = 0;
        long cnt = 0L;
        while (i < intervals.length) {
            int left = intervals[i][0];
            int right = intervals[i][1];
            int j = i;
            while (j < intervals.length && right >= intervals[j][0]) {
                right = Math.max(right, intervals[j++][1]);
            }
            cnt += right - left + 1;
            i = j;
        }
        return (brightness + 3 - 1) / 3 * cnt;

    }

    // 3952. 下标覆盖处的最大总和 (Maximum Total Value of Covered Indices)
    private long[][] memo3952;
    private boolean[] pre3952;
    private String s3952;
    private int[] nums3952;

    public long maxTotal(int[] nums, String s) {
        int n = nums.length;
        this.s3952 = s;
        this.nums3952 = nums;
        this.pre3952 = new boolean[n + 1];
        for (int i = 0; i < n; ++i) {
            pre3952[i + 1] = pre3952[i] || (s.charAt(i) == '0');
        }
        this.memo3952 = new long[n][2];
        for (long[] r : memo3952) {
            Arrays.fill(r, Long.MAX_VALUE);
        }
        return dfs3952(n - 1, 0);

    }

    private long dfs3952(int i, int j) {
        if (i < 0) {
            return 0L;
        }
        if (!pre3952[i + 1] && j == 1) {
            return Long.MIN_VALUE / 2;
        }
        if (memo3952[i][j] != Long.MAX_VALUE) {
            return memo3952[i][j];
        }
        if (s3952.charAt(i) == '0') {
            return memo3952[i][j] = dfs3952(i - 1, 0) + (j == 1 ? nums3952[i] : 0);
        }
        if (j == 0) {
            return memo3952[i][j] = Math.max(dfs3952(i - 1, 0) + nums3952[i], dfs3952(i - 1, 1));
        }
        if (pre3952[i + 1]) {
            return memo3952[i][j] = dfs3952(i - 1, 1) + nums3952[i];
        }
        return memo3952[i][j] = Long.MIN_VALUE / 2;
    }

    // 3954. 区间内的兼容数字之和 I (Sum of Compatible Numbers in Range I)
    public int sumOfGoodIntegers(int n, int k) {
        int res = 0;
        for (int x = Math.max(0, n - k); x <= n + k; ++x) {
            if ((n & x) == 0) {
                res += x;
            }
        }
        return res;

    }

    // 3955. 成本限制的有效二进制字符串 (Valid Binary Strings With Cost Limit)
    private List<String> res3955;
    private int n3955;
    private int k3955;
    private StringBuilder path3955;

    public List<String> generateValidStrings(int n, int k) {
        this.res3955 = new ArrayList<>();
        this.n3955 = n;
        this.k3955 = k;
        this.path3955 = new StringBuilder();
        dfs3955(0);
        return res3955;
    }

    private void dfs3955(int c) {
        if (path3955.length() == n3955) {
            res3955.add(path3955.toString());
            return;
        }
        path3955.append('0');
        dfs3955(c);
        path3955.deleteCharAt(path3955.length() - 1);
        if ((path3955.length() == 0 || path3955.charAt(path3955.length() - 1) == '0')
                && c + path3955.length() <= k3955) {
            int nc = c + path3955.length();
            path3955.append('1');
            dfs3955(nc);
            path3955.deleteCharAt(path3955.length() - 1);
        }
    }

    // 3959. 判定好整数 (Check Good Integer)
    public boolean checkGoodInteger(int n) {
        int squareSum = 0;
        int digitSum = 0;
        while (n != 0) {
            int m = n % 10;
            squareSum += m * m;
            digitSum += m;
            n /= 10;
        }
        return squareSum - digitSum >= 50;

    }

    // 3960. 频率平衡子数组 (Frequency Balance Subarray)
    public int getLength(int[] nums) {
        Map<Integer, Integer> map = new HashMap<>();
        Map<Integer, Integer> cnts = new HashMap<>();
        int res = 0;
        for (int i = 0; i < nums.length; ++i) {
            map.clear();
            cnts.clear();
            for (int j = i; j < nums.length; ++j) {
                int c = map.getOrDefault(nums[j], 0);
                if (c != 0) {
                    cnts.merge(c, -1, Integer::sum);
                    if (cnts.get(c) == 0) {
                        cnts.remove(c);
                    }
                }
                map.merge(nums[j], 1, Integer::sum);
                cnts.merge(c + 1, 1, Integer::sum);
                if (map.size() == 1) {
                    res = Math.max(res, j - i + 1);
                } else if (cnts.size() == 2) {
                    int c1 = 0;
                    int c2 = 0;
                    for (int cnt : cnts.keySet()) {
                        if (c1 == 0) {
                            c1 = cnt;
                        } else if (c2 == 0) {
                            c2 = cnt;
                        }
                    }
                    if (c1 * 2 == c2 || c2 * 2 == c1) {
                        res = Math.max(res, j - i + 1);
                    }
                }
            }
        }
        return res;

    }

    // 3961. 设备评分的最大和 (Maximize Sum of Device Ratings)
    public long maxRatings(int[][] units) {
        int n = units[0].length;
        long res = 0L;
        if (n == 1) {
            for (int[] unit : units) {
                res += unit[0];
            }
            return res;
        }
        int mn1 = Integer.MAX_VALUE;
        int mn2 = Integer.MAX_VALUE;
        for (int[] unit : units) {
            int min1 = Integer.MAX_VALUE;
            int min2 = Integer.MAX_VALUE;
            for (int x : unit) {
                if (x <= min1) {
                    min2 = min1;
                    min1 = x;
                } else if (x <= min2) {
                    min2 = x;
                }
            }
            res += min2;
            mn2 = Math.min(min2, mn2);
            mn1 = Math.min(min1, mn1);
        }
        res += mn1 - mn2;
        return res;

    }

    // 3963. 构造恰好一条路径的网格 (Create Grid With Exactly One Path)
    public String[] createGrid(int m, int n) {
        String[] res = new String[m];
        for (int i = 0; i < m; ++i) {
            StringBuilder row = new StringBuilder();
            for (int j = 0; j < n; ++j) {
                if (i == 0 || j == n - 1) {
                    row.append(".");
                } else {
                    row.append("#");
                }
            }
            res[i] = row.toString();
        }
        return res;

    }

    // 3964. 照亮道路的最少灯泡数 (Minimum Lights to Illuminate a Road)
    public int minLights(int[] lights) {
        int n = lights.length;
        int[] diff = new int[n + 1];
        for (int i = 0; i < n; ++i) {
            if (lights[i] > 0) {
                ++diff[Math.max(0, i - lights[i])];
                --diff[Math.min(n, i + lights[i] + 1)];
            }
        }
        int res = 0;
        int s = 0;
        int cur = 0;
        for (int i = 0; i < n; ++i) {
            s += diff[i];
            if (s == 0) {
                ++cur;
            } else {
                res += (cur + 2) / 3;
                cur = 0;
            }
        }
        res += (cur + 2) / 3;
        return res;
    }

    // 3966. 统计范围内的好整数 (Count Good Integers in a Range)
    private int k3966;

    public long goodIntegers(long l, long r, int k) {
        this.k3966 = k;
        return cal3966(r) - cal3966(l - 1);

    }

    private String s3966;
    private int n3966;
    private long[][] memo3966;

    private long cal3966(long x) {
        this.s3966 = String.valueOf(x);
        this.n3966 = s3966.length();
        this.memo3966 = new long[n3966][10];
        return dfs3966(0, 0, true, false);
    }

    private long dfs3966(int i, int j, boolean isLimit, boolean isNum) {
        if (i == n3966) {
            return isNum ? 1 : 0;
        }
        if (!isLimit && isNum && memo3966[i][j] != 0L) {
            return memo3966[i][j];
        }
        long res = 0L;
        if (!isNum) {
            res = dfs3966(i + 1, j, false, false);
        }
        int up = isLimit ? s3966.charAt(i) - '0' : 9;
        for (int d = isNum ? 0 : 1; d <= up; ++d) {
            if (!isNum || Math.abs(j - d) <= k3966) {
                res += dfs3966(i + 1, d, isLimit && up == d, true);
            }
        }
        if (!isLimit && isNum) {
            memo3966[i][j] = res;
        }
        return res;
    }

    // 3965. 任务完成时间 I (Finish Time of Tasks I)
    private List<Integer>[] g3965;
    private int[] baseTime3965;

    public long finishTime(int n, int[][] edges, int[] baseTime) {
        this.g3965 = new ArrayList[n];
        this.baseTime3965 = baseTime;
        Arrays.setAll(g3965, o -> new ArrayList<>());
        for (int[] e : edges) {
            g3965[e[0]].add(e[1]);
        }
        return dfs3965(0);
    }

    private long dfs3965(int x) {
        long latest = (long) -1e12;
        long earliest = (long) 1e12;
        for (int y : g3965[x]) {
            long t = dfs3965(y);
            latest = Math.max(latest, t);
            earliest = Math.min(earliest, t);
        }
        return Math.max(0L, latest - earliest + latest) + baseTime3965[x];
    }

    // 3968. 移动后的最大曼哈顿距离 (Maximum Manhattan Distance After All Moves)
    public int maxDistance(String moves) {
        int cnt = 0;
        int x = 0;
        int y = 0;
        Map<Character, int[]> dir = new HashMap<>();
        dir.put('L', new int[] { -1, 0 });
        dir.put('R', new int[] { 1, 0 });
        dir.put('U', new int[] { 0, 1 });
        dir.put('D', new int[] { 0, -1 });
        for (char d : moves.toCharArray()) {
            if (d == '_') {
                ++cnt;
            } else {
                int dx = dir.get(d)[0];
                int dy = dir.get(d)[1];
                x += dx;
                y += dy;
            }
        }
        return Math.abs(x) + Math.abs(y) + cnt;
    }

    // 3969. 求和后首尾数字相同的有效子数组 I (Valid Subarrays With Matching Sum Digits I)
    public int countValidSubarrays(int[] nums, int x) {
        int res = 0;
        int n = nums.length;
        for (int i = 0; i < n; ++i) {
            long s = 0L;
            for (int j = i; j < n; ++j) {
                s += nums[j];
                if (s % 10 == x && String.valueOf(s).charAt(0) - '0' == x) {
                    ++res;
                }
            }
        }
        return res;

    }

    // 3970. 最多 K 个连续相同字符的最短路径 (Shortest Path With At Most K Consecutive Identical
    // Characters)
    public int shortestPath(int n, int[][] edges, String labels, int k) {
        Map<Integer, Integer> dis = new HashMap<>();
        dis.put(1, 0);
        List<int[]>[] g = new ArrayList[n];
        Arrays.setAll(g, o -> new ArrayList<>());
        for (int[] e : edges) {
            int u = e[0];
            int v = e[1];
            int w = e[2];
            g[u].add(new int[] { v, w });
        }
        Queue<int[]> q = new PriorityQueue<>(new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                return Integer.compare(o1[0], o2[0]);
            }

        });
        // d, k, x
        q.offer(new int[] { 0, 1, 0 });
        while (!q.isEmpty()) {
            int[] cur = q.poll();
            int d = cur[0];
            int curK = cur[1];
            int x = cur[2];
            if (x == n - 1) {
                return d;
            }
            for (int[] nxt : g[x]) {
                int y = nxt[0];
                int dx = nxt[1];
                if (labels.charAt(y) != labels.charAt(x)) {
                    int key = y * k + 1;
                    if (d + dx < dis.getOrDefault(key, Integer.MAX_VALUE / 2)) {
                        dis.put(key, d + dx);
                        q.offer(new int[] { d + dx, 1, y });
                    }
                } else if (curK + 1 <= k) {
                    int key = y * k + curK + 1;
                    if (d + dx < dis.getOrDefault(key, Integer.MAX_VALUE / 2)) {
                        dis.put(key, d + dx);
                        q.offer(new int[] { d + dx, curK + 1, y });
                    }
                }
            }
        }
        return -1;
    }

    // 3974. K 个元素的最大总和 (Maximum Total Sum of K Selected Elements)
    public long maxSum(int[] nums, int k, int mul) {
        long res = 0L;
        Arrays.sort(nums);
        for (int i = nums.length - 1; i >= nums.length - k; --i) {
            res += (long) nums[i] * Math.max(1, mul--);
        }
        return res;

    }

    // 3975. 筛选忙碌区间 (Filter Occupied Intervals)
    public List<List<Integer>> filterOccupiedIntervals(int[][] occupiedIntervals, int freeStart, int freeEnd) {
        Arrays.sort(occupiedIntervals, new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                return Integer.compare(o1[0], o2[0]);
            }

        });
        List<List<Integer>> res = new ArrayList<>();
        int i = 0;
        int n = occupiedIntervals.length;
        while (i < n) {
            int l = occupiedIntervals[i][0];
            int r = occupiedIntervals[i][1];
            int j = i;
            while (j < n && occupiedIntervals[j][0] - 1 <= r) {
                r = Math.max(r, occupiedIntervals[j++][1]);
            }
            if (freeStart > r || freeEnd < l) {
                res.add(List.of(l, r));
            } else {
                if (l <= freeStart - 1) {
                    res.add(List.of(l, freeStart - 1));
                }
                if (freeEnd + 1 <= r) {
                    res.add(List.of(freeEnd + 1, r));
                }
            }
            i = j;
        }
        return res;

    }

    // 3977. 有限电量到达目标节点的最少时间 (Minimum Time to Reach Target With Limited Power)
    public long[] minTimeMaxPower(int n, int[][] edges, int power, int[] cost, int source, int target) {
        List<int[]>[] g = new ArrayList[n];
        Arrays.setAll(g, o -> new ArrayList<>());
        for (int[] edge : edges) {
            int u = edge[0];
            int v = edge[1];
            int t = edge[2];
            g[u].add(new int[] { v, t });
        }
        long[][] dis = new long[n][power + 1];
        for (long[] r : dis) {
            Arrays.fill(r, Long.MAX_VALUE);
        }
        dis[source][power] = 0L;
        Queue<long[]> q = new PriorityQueue<>(new Comparator<long[]>() {

            @Override
            public int compare(long[] o1, long[] o2) {
                if (o1[0] == o2[0]) {
                    return Long.compare(o2[1], o1[1]);
                }
                return Long.compare(o1[0], o2[0]);

            }

        });
        // t, p, x
        q.offer(new long[] { 0L, power, source });
        while (!q.isEmpty()) {
            long[] cur = q.poll();
            long t = cur[0];
            int p = (int) cur[1];
            int x = (int) cur[2];
            if (x == target) {
                return new long[] { t, p };
            }
            if (p >= cost[x]) {
                for (int[] nxt : g[x]) {
                    int y = nxt[0];
                    int dt = nxt[1];
                    if (t + dt < dis[y][p - cost[x]]) {
                        dis[y][p - cost[x]] = t + dt;
                        q.offer(new long[] { t + dt, p - cost[x], y });
                    }
                }
            }
        }
        return new long[] { -1L, -1L };
    }

    // 3978. 唯一中间元素 (Unique Middle Element)
    public boolean isMiddleElementUnique(int[] nums) {
        int n = nums.length;
        int x = nums[n / 2];
        for (int i = 0; i < n; ++i) {
            if (i != n / 2 && x == nums[i]) {
                return false;
            }
        }
        return true;

    }

    // 3979. 最大有效数对和 (Maximum Valid Pair Sum)
    public int maxValidPairSum(int[] nums, int k) {
        int pre = Integer.MIN_VALUE / 2;
        int res = 0;
        for (int i = k - 1; i < nums.length; ++i) {
            res = Math.max(res, nums[i] + pre);
            pre = Math.max(pre, nums[i - k + 1]);

        }
        return res;
    }

    // 3980. 变换二进制字符串的最少操作次数 (Minimum Operations to Transform Binary String)
    private char[] s1_3980;
    private char[] s2_3980;
    private int[] memo3980;
    private int n3980;

    public int minOperations(String s1, String s2) {
        this.s1_3980 = s1.toCharArray();
        this.s2_3980 = s2.toCharArray();
        this.n3980 = s1.length();
        this.memo3980 = new int[n3980];
        Arrays.fill(memo3980, -1);
        int res = dfs3980(0);
        if (res >= Integer.MAX_VALUE / 2) {
            return -1;
        }
        return res;

    }

    private int dfs3980(int i) {
        if (i == n3980) {
            return 0;
        }
        if (memo3980[i] != -1) {
            return memo3980[i];
        }
        int res = Integer.MAX_VALUE / 2;
        if (s1_3980[i] == s2_3980[i]) {
            res = Math.min(res, dfs3980(i + 1));
            if (i < n3980 - 1 && s1_3980[i + 1] == '1' && s2_3980[i + 1] == '0') {
                res = Math.min(res, dfs3980(i + 2) + 2);
            }
        } else {
            if (s1_3980[i] == '0') {
                res = Math.min(res, dfs3980(i + 1) + 1);
                if (i < n3980 - 1 && s1_3980[i + 1] == '1' && s2_3980[i + 1] == '0') {
                    res = Math.min(res, dfs3980(i + 2) + 3);
                }
            } else {
                if (i < n3980 - 1) {
                    if (s1_3980[i + 1] == '1' && s2_3980[i + 1] == '0') {
                        res = Math.min(res, dfs3980(i + 2) + 1);
                        // 111 -> 000
                        if (i < n3980 - 2 && s1_3980[i + 2] == '1' && s2_3980[i + 2] == '0') {
                            res = Math.min(res, dfs3980(i + 3) + 3);
                        }
                    } else if (s1_3980[i + 1] == '0' && s2_3980[i + 1] == '1') {
                        res = Math.min(res, dfs3980(i + 2) + 3);
                        if (i < n3980 - 2 && s1_3980[i + 2] == '1' && s2_3980[i + 2] == '0') {
                            res = Math.min(res, dfs3980(i + 3) + 5);
                        }
                    } else {
                        res = Math.min(res, dfs3980(i + 2) + 2);
                        if (i < n3980 - 2 && s1_3980[i + 2] == '1' && s2_3980[i + 2] == '0') {
                            res = Math.min(res, dfs3980(i + 3) + 4);
                        }
                    }
                }
            }
        }
        return memo3980[i] = res;
    }

    // 3982. 最大数字范围的整数之和 (Sum of Integers with Maximum Digit Range)
    public int maxDigitRange(int[] nums) {
        int diff = 0;
        int res = 0;
        for (int x : nums) {
            int mx = 0;
            int mn = 9;
            int v = x;
            while (x > 0) {
                int d = x % 10;
                mx = Math.max(mx, d);
                mn = Math.min(mn, d);
                x /= 10;
            }
            if (mx - mn > diff) {
                diff = mx - mn;
                res = v;
            } else if (mx - mn == diff) {
                res += v;
            }
        }
        return res;

    }

    // 3983. 一次替换后的子序列 (Subsequence After One Replacement)
    public boolean canMakeSubsequence(String s, String t) {
        int m = s.length();
        int n = t.length();
        if (m > n) {
            return false;
        }
        if (m == 1) {
            return true;
        }
        int[] left = new int[m];
        Arrays.fill(left, Integer.MAX_VALUE / 2);
        int i = 0;
        for (int j = 0; j < n && i < m; ++j) {
            if (s.charAt(i) == t.charAt(j)) {
                left[i++] = j;
            }
        }
        int[] right = new int[m];
        Arrays.fill(right, -1);
        i = m - 1;
        for (int j = n - 1; j >= 0 && i >= 0; --j) {
            if (s.charAt(i) == t.charAt(j)) {
                right[i--] = j;
            }
        }
        for (int j = 1; j < m - 1; ++j) {
            if (left[j - 1] + 1 < right[j + 1]) {
                return true;
            }
        }
        return right[1] > 0 || left[m - 2] < n - 1;

    }

    // 3984. 可整除游戏 (Divisible Game)
    public int divisibleGame(int[] nums) {
        int MOD = 1_000_000_007;
        boolean f = true;
        for (int x : nums) {
            if (x != 1) {
                f = false;
                break;
            }
        }
        if (f) {
            return MOD - 2;
        }
        Set<Integer> primes = new HashSet<>();
        for (int x : nums) {
            for (int p = 2; p * p <= x; p++) {
                if (x % p == 0) {
                    primes.add(p);
                    do {
                        x /= p;
                    } while (x % p == 0);
                }
            }
            if (x > 1) {
                primes.add(x);
            }
        }
        List<Integer> a = new ArrayList<>(primes);
        Collections.sort(a);
        int diff = Integer.MIN_VALUE;
        int k = 0;
        for (int p : a) {
            int s = 0;
            int pre = 0;
            int mx = Integer.MIN_VALUE;
            for (int x : nums) {
                s += x % p == 0 ? x : -x;
                mx = Math.max(mx, s - pre);
                pre = Math.min(pre, s);
            }
            if (mx > diff) {
                diff = mx;
                k = p;
            }

        }
        return (int) ((long) diff * k % MOD + MOD) % MOD;
    }

    // 3986. 统计起止时间经过的秒数 (Number of Elapsed Seconds Between Two Times)
    public int secondsBetweenTimes(String startTime, String endTime) {
        return cal3986(endTime) - cal3986(startTime);

    }

    private int cal3986(String s) {
        String[] a = s.split(":");
        return Integer.parseInt(a[0]) * 3600 + Integer.parseInt(a[1]) * 60 + Integer.parseInt(a[2]);
    }

    // 3987. 处理所有元素的成本 (Minimum Total Cost to Process All Elements)
    public int minimumCost(int[] nums, int k) {
        final int MOD = 1_000_000_007;
        long c = 0L;
        long s = k;
        for (int x : nums) {
            long d = Math.max(0L, x - s);
            long t = (d + k - 1) / k;
            c += t;
            s += t * k - x;
            c %= MOD;
        }
        return (int) ((1L + c) * c / 2 % MOD);
    }

    // 3988. 创建一个恰好有 K 条路径的网格图 I (Create Grid With Exactly K Paths I)
    public String[] createGrid(int m, int n, int k) {
        int[][] f = new int[m][n];
        f[0][0] = 1;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                if (i - 1 >= 0 && j - 1 >= 0) {
                    f[i][j] = f[i - 1][j] + f[i][j - 1];
                } else if (i - 1 >= 0) {
                    f[i][j] = f[i - 1][j];
                } else if (j - 1 >= 0) {
                    f[i][j] = f[i][j - 1];
                }
            }
        }
        if (f[m - 1][n - 1] < k) {
            return new String[0];
        }
        boolean rev = false;
        if (m > n) {
            int t = m;
            m = n;
            n = t;
            rev = true;
        }
        char[][] res = new char[m][n];
        for (int i = 0; i < m; ++i) {
            Arrays.fill(res[i], '#');
        }
        for (int j = 0; j < n; ++j) {
            res[0][j] = '.';
        }
        for (int i = 0; i < m; ++i) {
            res[i][n - 1] = '.';
        }
        if (k == 2) {
            res[1][n - 2] = '.';
        }
        if (k == 3) {
            res[1][n - 2] = '.';
            res[1][n - 3] = '.';
        }
        if (k == 4) {
            if (n >= 4) {
                res[1][n - 2] = '.';
                res[1][n - 3] = '.';
                res[1][n - 4] = '.';
            } else {
                return new String[] { "..#", "...", "#.." };
            }
        }
        if (rev) {
            char[][] tmp = new char[n][m];
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    tmp[j][i] = res[i][j];
                }
            }
            res = tmp;
        }
        String[] ans = new String[res.length];
        for (int i = 0; i < res.length; ++i) {
            ans[i] = new String(res[i]);
        }
        return ans;
    }

    // 3989. 网格中保持一致的最大列数 (Maximum Consistent Columns in a Grid)
    public int maxConsistentColumns(int[][] grid, int limit) {
        int n = grid[0].length;
        int[] f = new int[n];
        for (int i = 0; i < n; ++i) {
            int mx = 0;
            for (int j = i - 1; j >= 0; --j) {
                if (f[j] > mx && check3989(i, j, grid, limit)) {
                    mx = f[j];
                }
            }
            f[i] = mx + 1;
        }
        int res = 0;
        for (int i = 0; i < n; ++i) {
            res = Math.max(res, f[i]);
        }
        return res;
    }

    private boolean check3989(int i, int j, int[][] grid, int limit) {
        for (int[] r : grid) {
            if (Math.abs(r[i] - r[j]) > limit) {
                return false;
            }
        }
        return true;
    }

    // 3989. 网格中保持一致的最大列数 (Maximum Consistent Columns in a Grid)
    private int[] memo3989;
    private int limit3989;
    private int[][] grid3989;

    public int maxConsistentColumns2(int[][] grid, int limit) {
        int n = grid[0].length;
        this.memo3989 = new int[n];
        this.limit3989 = limit;
        this.grid3989 = grid;
        int res = 0;
        for (int i = 0; i < n; ++i) {
            res = Math.max(res, dfs3989(i));
        }
        return res;
    }

    private int dfs3989(int i) {
        if (memo3989[i] != 0) {
            return memo3989[i];
        }
        int mx = 0;
        for (int j = i - 1; j >= 0; --j) {
            if (dfs3989(j) > mx && check3989(i, j)) {
                mx = Math.max(mx, dfs3989(j));
            }
        }
        return memo3989[i] = mx + 1;
    }

    private boolean check3989(int i, int j) {
        for (int[] r : grid3989) {
            if (Math.abs(r[i] - r[j]) > limit3989) {
                return false;
            }
        }
        return true;
    }

    // 3992. 重新排列字符串以避免字符对 (Rearrange String to Avoid Character Pairs)
    public String rearrangeString(String s, char x, char y) {
        StringBuilder res = new StringBuilder();
        for (char c : s.toCharArray()) {
            if (c == y) {
                res.insert(0, c);
            } else {
                res.append(c);
            }
        }
        return res.toString();

    }

    // 3993. 交替数列的最大元素 (Maximum Value of an Alternating Sequence)
    public long maximumValue(int n, int s, int m) {
        if ((n & 1) != 0) {
            --n;
        }
        return s + (long) m * n / 2 - Math.max(0, n - 1) / 2;
    }

    // 3996. 偶数次骑士移动 (Even Number of Knight Moves)
    public boolean canReach(int[] start, int[] target) {
        int x = start[0];
        int y = start[1];
        int tx = target[0];
        int ty = target[1];
        int d = Math.abs(x - tx) + Math.abs(y - ty);
        return d % 2 == 0;
    }

    // 3997. 统计二叉树中支配节点的数量 (Count Dominant Nodes in a Binary Tree)
    private int res3997;

    public int countDominantNodes(TreeNode root) {
        dfs3997(root);
        return res3997;
    }

    private int dfs3997(TreeNode node) {
        if (node == null) {
            return 0;
        }
        int left = dfs3997(node.left);
        int right = dfs3997(node.right);
        int mx = Math.max(Math.max(left, right), node.val);
        if (mx == node.val) {
            res3997++;
        }
        return mx;
    }

    // 3995. 转换字符串的最小成本 III (Minimum Cost to Convert String III)
    private record Pair3995<T, U>(T first, U second) {
    }

    private Map<String, List<Pair3995<String, Integer>>> g3995;
    private int n3995;
    private int[] memo3995;
    private String source3995;
    private String target3995;

    public int minCost(String source, String target, List<List<String>> rules, int[] costs) {
        this.source3995 = source;
        this.target3995 = target;
        this.n3995 = source.length();
        this.g3995 = new HashMap<>();
        this.memo3995 = new int[n3995];
        Arrays.fill(memo3995, -1);
        for (int i = 0; i < rules.size(); i++) {
            List<String> rule = rules.get(i);
            String pattern = rule.get(0);
            String replacement = rule.get(1);
            int cost = costs[i];
            int cnt = 0;
            for (char c : pattern.toCharArray()) {
                if (c == '*') {
                    ++cnt;
                }
            }
            g3995.computeIfAbsent(pattern, k -> new ArrayList<>()).add(new Pair3995<>(replacement, cost + cnt));
        }
        int res = dfs3995(0);
        if (res >= Integer.MAX_VALUE / 2) {
            return -1;
        }
        return res;

    }

    private int dfs3995(int i) {
        if (i == n3995) {
            return 0;
        }
        if (memo3995[i] != -1) {
            return memo3995[i];
        }
        int res = Integer.MAX_VALUE / 2;
        if (source3995.charAt(i) == target3995.charAt(i)) {
            res = Math.min(res, dfs3995(i + 1));
        }
        for (Map.Entry<String, List<Pair3995<String, Integer>>> entry : g3995.entrySet()) {
            String pattern = entry.getKey();
            List<Pair3995<String, Integer>> replacements = entry.getValue();
            if (i + pattern.length() <= n3995
                    && isPattern3995(pattern, source3995.substring(i, i + pattern.length()))) {
                for (Pair3995<String, Integer> replacement : replacements) {
                    if (replacement.first().equals(target3995.substring(i, i + pattern.length()))) {
                        int cost = replacement.second();
                        res = Math.min(res, cost + dfs3995(i + replacement.first().length()));
                    }
                }
            }
        }
        return memo3995[i] = res;
    }

    private boolean isPattern3995(String s, String t) {
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) != '*' && s.charAt(i) != t.charAt(i)) {
                return false;
            }
        }
        return true;
    }

    // 3994. 划分数组的最少相邻交换次数 (Minimum Adjacent Swaps to Partition Array)
    public int minAdjacentSwaps(int[] nums, int a, int b) {
        int res = 0;
        int cnt1 = 0;
        int cnt2 = 0;
        final int MOD = 1_000_000_007;
        for (int x : nums) {
            if (x < a) {
                res += cnt1;
                res %= MOD;
                res += cnt2;
                res %= MOD;
            } else if (x <= b) {
                res += cnt2;
                res %= MOD;
                ++cnt1;
            } else {
                ++cnt2;
            }
        }
        return res;

    }

    // 4000. 给定数位和的最大整数 (Largest Integer With Given Digit Sum)
    public int largestInteger(int n, int s) {
        if (n * 9 < s) {
            return -1;
        }
        int res = 0;
        while (n-- > 0 || s > 0) {
            int d = Math.min(9, s);
            res = res * 10 + d;
            s -= d;
        }
        return res;
    }

    // 4001. 聚合两个时间序列 (Aggregate Two Time Series)
    public List<List<Integer>> aggregateTimeSeries(int[][] series1, int[][] series2) {
        int i = 0;
        int j = 0;
        int m = series1.length;
        int n = series2.length;
        List<List<Integer>> res = new ArrayList<>();
        while (i < m && j < n) {
            int s = series1[i][1] + series2[j][1];
            if (series1[i][0] < series2[j][0]) {
                res.add(List.of(series1[i++][0], s));
            } else if (series1[i][0] > series2[j][0]) {
                res.add(List.of(series2[j++][0], s));
            } else {
                res.add(List.of(series1[i][0], s));
                ++i;
                ++j;
            }
        }
        while (i < m) {
            res.add(List.of(series1[i][0], series1[i][1]));
            ++i;
        }
        while (j < n) {
            res.add(List.of(series2[j][0], series2[j][1]));
            ++j;
        }
        return res;

    }

    // 4003. 交替方向的最小路径代价 III (Minimum Cost Path with Alternating Directions III)
    public long minCost(int m, int n, int[][] penalty) {
        long[][][] dis = new long[m][n][2];
        for (long[][] r : dis) {
            for (long[] c : r) {
                Arrays.fill(c, Long.MAX_VALUE / 2);
            }
        }
        dis[0][0][0] = 1L;
        Queue<long[]> q = new PriorityQueue<>(new Comparator<long[]>() {

            @Override
            public int compare(long[] o1, long[] o2) {
                return Long.compare(o1[0], o2[0]);
            }

        });
        int[][] dirs = new int[][] { { 0, -1 }, { 1, 0 }, { -1, 0 }, { 0, 1 } };

        // d, x, y, odd/even
        q.offer(new long[] { 1L, 0, 0, 0 });
        while (!q.isEmpty()) {
            long[] cur = q.poll();
            long d = cur[0];
            int x = (int) cur[1];
            int y = (int) cur[2];
            int odd = (int) cur[3];
            if (x == m - 1 && y == n - 1) {
                return d;
            }
            if (d > dis[x][y][odd]) {
                continue;
            }
            int nxt = odd ^ 1;
            // 原地不动
            if (d + penalty[x][y] < dis[x][y][nxt]) {
                dis[x][y][nxt] = d + penalty[x][y];
                q.offer(new long[] { d + penalty[x][y], x, y, nxt });
            }
            for (int i = 0; i < 4; ++i) {
                int nx = x + dirs[i][0];
                int ny = y + dirs[i][1];
                if (nx >= 0 && ny >= 0 && nx < m && ny < n) {
                    long nDis = d + (nx + 1) * (ny + 1) + (((i & 1) != nxt) ? penalty[x][y] : 0);
                    if (nDis < dis[nx][ny][nxt]) {
                        dis[nx][ny][nxt] = nDis;
                        q.offer(new long[] { nDis, nx, ny, nxt });
                    }
                }
            }
        }
        return -1L;
    }

    // 4006. 统计有效前缀数目 (Count Valid Prefixes)
    public int countValidPrefixes(String s) {
        int res = 0;
        int[] cnts = new int[2];
        for (char c : s.toCharArray()) {
            ++cnts[c - '0'];
            if (Math.abs(cnts[0] - cnts[1]) <= 1) {
                ++res;
            }
        }
        return res;

    }

    // 4010. 数对的最大强度 (Maximize Pair Strength Using GCD)
    public long maxPairStrength(int[] nums) {
        int n = nums.length;
        long res = 0L;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                int g = gcd4010(nums[i], nums[j]);
                res = Math.max(res, ((long) nums[i] * nums[j]) / ((long) g * g));
            }
        }
        return res;
    }

    private int gcd4010(int a, int b) {
        return b == 0 ? a : gcd4010(b, a % b);
    }

    // 4011. 按奇偶比统计子数组 I (Count Subarrays With Even Odd Ratio I)
    public int countRatioSubarrays(int[] nums, int a, int b) {
        int n = nums.length;
        int res = 0;
        for (int i = 0; i < n; ++i) {
            int[] cnts = new int[2];
            for (int j = i; j < n; ++j) {
                ++cnts[nums[j] & 1];
                if (cnts[1] > 0 && cnts[0] * b <= cnts[1] * a) {
                    ++res;
                }
            }
        }
        return res;

    }

    // 4007. 栅栏的最宽宽度 (Widest Possible Fence)
    public int maximumWidth(int[] planks) {
        Map<Integer, Integer> cnts = new HashMap<>();
        for (int x : planks) {
            cnts.merge(x, 1, Integer::sum);
        }
        Map<Integer, Integer> pairs = new HashMap<>();
        for (Map.Entry<Integer, Integer> entry : cnts.entrySet()) {
            int x = entry.getKey();
            int c = entry.getValue();
            pairs.merge(x, c, Integer::sum);
            pairs.merge(x * 2, c / 2, Integer::sum);
            for (Map.Entry<Integer, Integer> entry2 : cnts.entrySet()) {
                int y = entry2.getKey();
                int c2 = entry2.getValue();
                if (y > x) {
                    pairs.merge(x + y, Math.min(c, c2), Integer::sum);
                }
            }
        }
        return Collections.max(pairs.values());

    }

    // 4012. 统计每个班次结束后的未完成任务数 (Count of Unfinished Tasks After Each Shift)
    public int[] countTasks(int[] tasks, int[] shifts) {
        int n = tasks.length;
        long[] pre = new long[n + 1];
        for (int i = 0; i < n; ++i) {
            pre[i + 1] = pre[i] + tasks[i];
        }
        int m = shifts.length;
        int[] res = new int[m];
        long s = 0L;
        for (int i = 0; i < m; ++i) {
            s += shifts[i];
            int l = 0;
            int r = n;
            while (l <= r) {
                int mid = l + (r - l) / 2;
                if (pre[mid] <= s) {
                    l = mid + 1;
                } else {
                    r = mid - 1;
                }
            }
            res[i] = n - l + 1;
            if (n == l - 1) {
                s = 0L;
            }
        }
        return res;
    }

    // 4008. 击败所有怪物的最小初始强度 (Minimum Initial Strength to Defeat All Monsters)
    public long minInitialStrength(int[] monsters, int[][] boosts) {
        int n = monsters.length;
        long[] diff = new long[n + 1];
        for (int[] boost : boosts) {
            int l = boost[0];
            int r = boost[1];
            int v = boost[2];
            diff[l] += v;
            diff[r + 1] -= v;
        }
        for (int i = 1; i <= n; ++i) {
            diff[i] += diff[i - 1];
        }
        long left = 0L;
        long right = 0L;
        for (int x : monsters) {
            right += x;
        }
        while (left <= right) {
            long mid = left + ((right - left) >> 1);
            if (canDefeatAll4008(monsters, diff, mid)) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        return right + 1;
    }

    private boolean canDefeatAll4008(int[] monsters, long[] diff, long t) {
        long s = t;
        for (int i = 0; i < monsters.length; ++i) {
            if (s + diff[i] < monsters[i]) {
                return false;
            }
            s = Math.max(0L, s - monsters[i]);
        }
        return true;
    }

    // 4014. 应用折扣后的最低总价 (Minimum Total Price After Applying Discounts)
    public double minPrice(int[] prices, int[] discounts) {
        Arrays.sort(prices);
        Arrays.sort(discounts);
        int j = discounts.length - 1;
        double total = 0.0D;
        for (int i = prices.length - 1; i >= 0; --i) {
            if (j >= 0) {
                total += prices[i] * (100D - discounts[j--]) / 100.0D;
            } else {
                total += prices[i];
            }
        }
        return total;

    }

    // 4015. 树的加权和 (Weighted Sum of a Tree)
    public long weightedSum(int[] parent, int[] nums) {
        int n = parent.length;
        List<Integer>[] g = new ArrayList[n];
        Arrays.setAll(g, o -> new ArrayList<>());
        for (int i = 1; i < n; ++i) {
            g[parent[i]].add(i);
        }
        int h = dfsHeight4015(0, g, 1);
        return dfs4015(0, g, nums, h, 1);
    }

    private long dfs4015(int x, List<Integer>[] g, int[] nums, int h, int d) {
        long res = (long) nums[x] * (h - d + 1);
        for (int y : g[x]) {
            res += dfs4015(y, g, nums, h, d + 1);
        }
        return res;
    }

    private int dfsHeight4015(int x, List<Integer>[] g, int h) {
        int res = h;
        for (int y : g[x]) {
            res = Math.max(res, dfsHeight4015(y, g, h + 1));
        }
        return res;
    }

    // 2029. 石子游戏 IX (Stone Game IX)
    public boolean stoneGameIX(int[] stones) {
        int[] cnt = new int[3];
        for (int x : stones) {
            cnt[x % 3]++;
        }

        int n = stones.length;
        // 小技巧：交换 cnt[1] 和 cnt[2] 再调用 check，相当于 Alice 第一回合移除了 2
        return check2029(n, cnt.clone()) || check2029(n, new int[] { cnt[0], cnt[2], cnt[1] });
    }

    private boolean check2029(int n, int[] cnt) {
        if (cnt[1] == 0) {
            return false;
        }
        cnt[1]--;
        // 第一回合 Alice 移除 1，后面两人交替移除 1 和 2，中途可以插入 cnt[0] 个 0
        int rounds = 1 + Math.min(cnt[1], cnt[2]) * 2 + cnt[0];
        if (cnt[1] > cnt[2]) { // 可以再移除一个 1
            rounds++;
        }
        return rounds < n && rounds % 2 > 0;
    }

    // 4020. 电梯请求 I (Elevator Requests I)
    public int elevatorRequests(int n, int[] requests) {
        int res = requests[0];
        for (int i = 1; i < requests.length; ++i) {
            res += Math.abs(requests[i] - requests[i - 1]);
        }
        return res;

    }

    // 4021. 得到旋转回文字符串的最少操作次数 I (Minimum Operations to Make a Rotated Palindrome I)
    public int minOperations(String s) {
        int res = Integer.MAX_VALUE;
        int n = s.length();
        for (int i = 0; i < n; ++i) {
            int cnt = i;
            String ss = s.substring(i) + s.substring(0, i);
            int l = 0;
            int r = n - 1;
            while (l < r) {
                int x = ss.charAt(l) - '0';
                int y = ss.charAt(r) - '0';
                int d = Math.abs(x - y);
                cnt += Math.min(d, 26 - d);
                ++l;
                --r;
            }
            res = Math.min(res, cnt);
        }
        return res;

    }

    // 4024. 最近的可用无人机 (Nearest Available Drone)
    public int nearestDrone(int[][] drones, int[] target) {
        int d = Integer.MAX_VALUE;
        int res = -1;
        for (int i = 0; i < drones.length; ++i) {
            int dist = Math.abs(drones[i][0] - target[0]) + Math.abs(drones[i][1] - target[1]);
            if (dist <= drones[i][2] && dist < d) {
                d = dist;
                res = i;
            }
        }
        return res;

    }

    // 4025. 交通灯的最大等待时间 (Minimize the Maximum Waiting Time at Synchronized Traffic
    // Lights)
    public int minPenalty(int period, int[] lights, int[] arrivalTime) {
        int mx = 0;
        for (int x : lights) {
            mx = Math.max(mx, x);
        }
        int res = 0;
        for (int a : arrivalTime) {
            int r = a % period;
            if (r < mx) {
                continue;
            }
            res = Math.max(res, period - r);
        }
        return res;

    }

    // 4027. 电梯请求 III (Elevator Requests III)
    private long[][] memo4027;
    private int[][] requests;
    private int start;

    public long elevatorRequests(int n, int start, int[][] requests) {
        int m = requests.length;
        this.requests = requests;
        this.start = start;
        this.memo4027 = new long[m][1 << m];
        for (long[] r : memo4027) {
            Arrays.fill(r, -1L);
        }
        long res = Long.MAX_VALUE;
        for (int i = 0; i < m; ++i) {
            res = Math.min(res, dfs4027(i, (1 << m) - 1));
        }
        return res;

    }

    private long dfs4027(int i, int mask) {
        if (memo4027[i][mask] != -1L) {
            return memo4027[i][mask];
        }
        int nMask = mask ^ (1 << i);
        if (nMask == 0) {
            return memo4027[i][mask] = Math.max(requests[i][0], Math.abs(requests[i][1] - start));
        }
        long res = Long.MAX_VALUE;
        for (int c = nMask; c > 0; c &= c - 1) {
            int lb = Integer.numberOfTrailingZeros(c);
            res = Math.min(res, dfs4027(lb, nMask) + Math.abs(requests[lb][1] - requests[i][1]));
        }
        return memo4027[i][mask] = Math.max(res, requests[i][0]);
    }

    // 4026. 工位的最大间隔 (Maximum Gap Between Stations)
    public int maximumGap(String skill, String station) {
        int n = skill.length();
        int m = station.length();
        int[] last = new int[n];
        int j = n - 1;
        for (int i = m - 1; i >= 0 && j >= 0; --i) {
            if (station.charAt(i) == skill.charAt(j)) {
                last[j--] = i;
            }
        }
        int res = 0;
        j = 0;
        for (int i = 0; i < m - 1; ++i) {
            if (j + 1 < n && station.charAt(i) == skill.charAt(j)) {
                res = Math.max(res, last[j + 1] - i);
                ++j;
            }
        }
        return res;

    }

    // 4030. 判断 ASCII 值回文 (Check ASCII Palindromic)
    public boolean isPalindromic(String s) {
        int n = s.length();
        int i = 0;
        int j = n - 1;
        while (i <= j) {
            String x = String.format("%8s", Integer.toBinaryString(s.charAt(i))).replace(' ', '0');
            String y = String.format("%8s", Integer.toBinaryString(s.charAt(j))).replace(' ', '0');
            StringBuilder sb = new StringBuilder(x);
            if (!sb.reverse().toString().equals(y)) {
                return false;
            }
            ++i;
            --j;
        }
        return true;
    }

    // 4031. 找到所有数组中消失的数字 II (Find All Numbers Disappeared in an Array II)
    public List<List<Integer>> findDisappearedNumbers(int[] nums, int lower, int upper) {
        Set<Integer> set = new HashSet<>();
        for (int x : nums) {
            set.add(x);
        }
        List<List<Integer>> res = new ArrayList<>();
        int x = lower;
        while (x <= upper) {
            int y = x;
            while (y <= upper && !set.contains(y)) {
                ++y;
            }
            if (y > x) {
                res.add(List.of(x, y - 1));
                x = y;
            } else {
                ++x;
            }
        }
        return res;
    }

    // 4032. 至多 K 个不同质因数集合的最长子数组 (Longest Subarray With at Most K Distinct Prime
    // Factors)
    class Solution4032 {
        private static final int MX = 100_001;
        private static final List<Integer>[] p = new ArrayList[MX];
        private static boolean initialized = false;

        public Solution4032() {
            if (initialized) {
                return;
            }
            initialized = true;
            Arrays.setAll(p, o -> new ArrayList<>());
            for (int i = 2; i < MX; ++i) {
                if (p[i].isEmpty()) {
                    for (int j = i; j < MX; j += i) {
                        p[j].add(i);
                    }
                }
            }
        }

        public int longestSubarray(int[] nums, int k) {
            int j = 0;
            int res = 0;
            Map<Integer, Integer> cnts = new HashMap<>();
            for (int i = 0; i < nums.length; ++i) {
                for (int x : p[nums[i]]) {
                    cnts.merge(x, 1, Integer::sum);
                }
                while (cnts.size() > k) {
                    for (int x : p[nums[j]]) {
                        cnts.merge(x, -1, Integer::sum);
                        if (cnts.get(x) == 0) {
                            cnts.remove(x);
                        }
                    }
                    ++j;
                }
                res = Math.max(res, i - j + 1);
            }
            return res;

        }
    }

    // 4034. 象到达目标格子的最少移动步数 (Minimum Bishop Moves to Reach Target)
    public int minBishopMoves(int[] source, int[] target) {
        int sx = source[0];
        int sy = source[1];
        int tx = target[0];
        int ty = target[1];
        if ((sx + sy) % 2 != (tx + ty) % 2) {
            return -1;
        }
        if (sx + sy == tx + ty || sx - sy == tx - ty) {
            return 1;
        }
        return 2;

    }

    // 4036. 字符对转换后字典序最大的字符串 (Lexicographically Largest String After Pair
    // Transformations)
    public String[] largestString(int[] nums) {
        int n = nums.length;
        String[] res = new String[n];
        for (int i = 0; i < n; ++i) {
            int x = nums[i];
            int cnt_z = 0;
            StringBuilder s = new StringBuilder();
            while (x >= (1 << 25)) {
                ++cnt_z;
                x -= 1 << 25;
            }
            for (; x != 0; x &= x - 1) {
                int lb = Integer.numberOfTrailingZeros(x);
                s.insert(0, (char) ('a' + lb));
            }
            while (cnt_z-- > 0) {
                s.insert(0, 'z');
            }
            res[i] = s.toString();
        }
        return res;

    }

    // 4035. 最多有效分割位置 I (Maximum Valid Split Positions I)
    public int maxValidSplits(int[] nums) {
        int n = nums.length;
        int res = check4035(nums);
        for (int i = 0; i < n; ++i) {
            int[] a = Arrays.copyOfRange(nums, 0, i);
            int[] b = Arrays.copyOfRange(nums, i + 1, n);
            int[] merged = new int[n - 1];
            System.arraycopy(a, 0, merged, 0, a.length);
            System.arraycopy(b, 0, merged, a.length, b.length);
            res = Math.max(res, check4035(merged));
        }
        return res;

    }

    private int check4035(int[] a) {
        int n = a.length;
        if (n <= 1) {
            return 0;
        }
        int res = 0;
        int[] suf = new int[n];
        suf[n - 1] = a[n - 1];
        for (int i = n - 2; i >= 0; --i) {
            suf[i] = gcd4035(suf[i + 1], a[i]);
        }
        int g = 0;
        for (int i = 0; i < n - 1; ++i) {
            g = gcd4035(g, a[i]);
            if (g == suf[i + 1]) {
                ++res;
            }
        }
        return res;
    }

    private int gcd4035(int a, int b) {
        return b == 0 ? a : gcd4035(b, a % b);
    }

    // 4038. 计算单个区间中出现的整数数量 (Count Integers Appearing in a Single Block)
    public int countSpecialIntegers(int[] nums) {
        Map<Integer, List<Integer>> cnts = new HashMap<>();
        for (int i = 0; i < nums.length; ++i) {
            int x = nums[i];
            cnts.computeIfAbsent(x, k -> new ArrayList<>()).add(i);
        }
        int res = 0;
        search: for (List<Integer> indices : cnts.values()) {
            for (int i = 1; i < indices.size(); ++i) {
                if (indices.get(i) - indices.get(i - 1) != 1) {
                    continue search;
                }
            }
            ++res;
        }
        return res;

    }

    // 4039. 解码值之和 (Sum of Decoded Numbers)
    public int sumDecoded(long[] nums) {
        final int MOD = 1_000_000_007;
        int res = 0;
        for (long val : nums) {
            long w = val % 10;
            long d = val / 10;
            long x = 0L;
            long y = 0L;
            String s = Long.toString(d);
            for (int i = 0; i < s.length(); ++i) {
                int c = s.charAt(i) - '0';
                if (i < w) {
                    x = (x * 10 + c) % MOD;
                } else {
                    y = (y * 10 + c) % MOD;
                }
            }
            res = (res + pow4039(x, y)) % MOD;
        }
        return res;

    }

    private int pow4039(long x, long y) {
        if (y == 0) {
            return 1;
        }
        final int MOD = 1_000_000_007;
        long res = pow4039(x, y / 2);
        res = (res * res) % MOD;
        if (y % 2 == 1) {
            res = (res * x) % MOD;
        }
        return (int) res;
    }

    // 4040. 构造子集和的最少操作次数 I (Minimum Operations to Form Subset Sum I)
    private int[][] memo4040;
    private int[] nums4040;

    public int minOperations4040(int[] nums, int sum) {
        int n = nums.length;
        this.memo4040 = new int[n][sum + 1];
        for (int[] r : memo4040) {
            Arrays.fill(r, -1);
        }
        this.nums4040 = nums;
        int res = dfs4040(n - 1, sum);
        return res >= Integer.MAX_VALUE / 2 ? -1 : res;
    }

    private int dfs4040(int i, int j) {
        if (j == 0) {
            return 0;
        }
        if (i < 0) {
            return Integer.MAX_VALUE / 2;
        }
        if (memo4040[i][j] != -1) {
            return memo4040[i][j];
        }
        int res = dfs4040(i - 1, j);
        int cnt = 0;
        while (j >= nums4040[i] << cnt) {
            res = Math.min(res, dfs4040(i - 1, j - (nums4040[i] << cnt)) + cnt);
            ++cnt;
        }
        cnt = 31 - Integer.numberOfLeadingZeros(nums4040[i]);
        while (cnt > 0 && j >= nums4040[i] >> cnt) {
            res = Math.min(res, dfs4040(i - 1, j - (nums4040[i] >> cnt)) + cnt);
            --cnt;
        }
        return memo4040[i][j] = res;
    }

    // 4043. 恰好有 K 对相等相邻字符的循环移位数量 (Count Rotations With Exactly K Equal Adjacent
    // Pairs)
    public int countRotations(String s, int k) {
        int n = s.length();
        int cnt = 0;
        for (int i = 0; i < n - 1; ++i) {
            if (s.charAt(i) == s.charAt(i + 1)) {
                ++cnt;
            }
        }
        int res = cnt == k ? 1 : 0;
        for (int i = 0; i < n - 1; ++i) {
            int cur = cnt;
            if (s.charAt(i) == s.charAt(i + 1)) {
                --cur;
            }
            if (s.charAt(0) == s.charAt((n - 1))) {
                ++cur;
            }
            if (cur == k) {
                ++res;
            }
        }
        return res;

    }

    // 4044. 统计好循环移位的数量 (Count Good Cyclic Rotations)
    public int countGoodRotations(int[] nums) {
        long s = 0L;
        long cur = 0L;
        int n = nums.length;
        for (int i = 0; i < n; ++i) {
            s += nums[i];
            if (i < n / 2) {
                cur += nums[i];
            }
        }
        int res = 0;
        for (int i = 0; i < n; ++i) {
            cur -= nums[i];
            cur += nums[(i + n / 2) % n];
            if (cur > s - cur) {
                ++res;
            }
        }

        return res;

    }

    // 4045. 统计机器人组数 (Count Robot Groups)
    public int countGroups(int[] position, int[] speed, int distance) {
        int n = speed.length;
        int mn = speed[n - 1];
        int res = 1;
        for (int i = n - 2; i >= 0; --i) {
            if (speed[i] <= mn && position[i + 1] - position[i] > distance) {
                mn = speed[i];
                ++res;
            }
        }
        return res;
    }

    // 4046. 至多 K 次转向的最小路径代价 (Minimum Cost Path With At Most K Turns)
    public int minCost(int[][] grid, int k) {
        int m = grid.length;
        int n = grid[0].length;
        int[][] dirs = { { 0, -1 }, { 0, 1 }, { -1, 0 }, { 1, 0 } };
        int[][][][] dis = new int[m][n][k + 1][4];
        for (int[][][] a : dis) {
            for (int[][] b : a) {
                for (int[] c : b) {
                    Arrays.fill(c, Integer.MAX_VALUE / 2);
                }
            }
        }
        Queue<int[]> q = new PriorityQueue<>(new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                return Integer.compare(o1[0], o2[0]);
            }

        });

        q.offer(new int[] { grid[0][0], 0, 0, k, 1 });
        q.offer(new int[] { grid[0][0], 0, 0, k, 3 });
        while (!q.isEmpty()) {
            int[] cur = q.poll();
            int d = cur[0];
            int x = cur[1];
            int y = cur[2];
            int curK = cur[3];
            int lastDir = cur[4];
            if (x == m - 1 && y == n - 1) {
                return d;
            }
            if (d > dis[x][y][curK][lastDir]) {
                continue;
            }
            for (int i = 0; i < 4; ++i) {
                int dx = dirs[i][0];
                int dy = dirs[i][1];
                int nx = x + dx;
                int ny = y + dy;
                if (nx >= 0 && nx < m && ny >= 0 && ny < n) {
                    int nxtK = i != lastDir ? curK - 1 : curK;
                    int nd = d + grid[nx][ny];
                    if (nxtK >= 0 && nd < dis[nx][ny][nxtK][i]) {
                        dis[nx][ny][nxtK][i] = nd;
                        q.offer(new int[] { nd, nx, ny, nxtK, i });
                    }
                }
            }
        }
        return -1;
    }

    // 4046. 至多 K 次转向的最小路径代价 (Minimum Cost Path With At Most K Turns)
    private int[][] grid4046;
    private int[][][][] memo4046;
    private int m4046;
    private int n4046;
    private int k4046;

    public int minCost2(int[][] grid, int k) {
        int m = grid.length;
        int n = grid[0].length;
        this.grid4046 = grid;
        this.m4046 = m;
        this.n4046 = n;
        this.k4046 = k;
        this.memo4046 = new int[m][n][k + 1][4];
        for (int[][][] a : memo4046) {
            for (int[][] b : a) {
                for (int[] c : b) {
                    Arrays.fill(c, Integer.MAX_VALUE / 2);
                }
            }
        }
        int res = Math.min(dfs4046(0, 0, 0, 1), dfs4046(0, 0, 0, 3));
        return res < Integer.MAX_VALUE / 2 ? res : -1;
    }

    private int dfs4046(int i, int j, int curK, int l) {
        if (i == m4046 - 1 && j == n4046 - 1) {
            return grid4046[i][j];
        }
        if (memo4046[i][j][curK][l] != Integer.MAX_VALUE / 2) {
            return memo4046[i][j][curK][l];
        }
        int[][] dirs = new int[][] { { 0, -1 }, { 0, 1 }, { -1, 0 }, { 1, 0 } };
        int res = Integer.MAX_VALUE / 2;
        for (int id = 0; id < 4; ++id) {
            int nx = i + dirs[id][0];
            int ny = j + dirs[id][1];
            if (nx >= 0 && nx < m4046 && ny >= 0 && ny < n4046) {
                int nk = l == id ? curK : curK + 1;
                if (nk <= k4046) {
                    res = Math.min(res, dfs4046(nx, ny, nk, id));
                }
            }
        }
        return memo4046[i][j][curK][l] = res + grid4046[i][j];
    }

    // 4048. 统计等间距出现整数数目 I (Count Values With Equally Spaced Occurrences I)
    public int countSpecialIntegers4048(int[] nums) {
        Map<Integer, List<Integer>> d = new HashMap<>();
        for (int i = 0; i < nums.length; ++i) {
            d.computeIfAbsent(nums[i], k -> new ArrayList<>()).add(i);
        }
        int res = 0;
        for (List<Integer> indices : d.values()) {
            if (indices.size() != 3) {
                continue;
            }
            if (indices.get(1) - indices.get(0) != indices.get(2) - indices.get(1)) {
                continue;
            }
            ++res;
        }
        return res;
    }

    // 4049. 统计等间距出现整数数目 II (Count Values With Equally Spaced Occurrences II)
    public int countSpecialIntegers4049(int[] nums) {
        Map<Integer, List<Integer>> d = new HashMap<>();
        for (int i = 0; i < nums.length; ++i) {
            d.computeIfAbsent(nums[i], k -> new ArrayList<>()).add(i);
        }
        int res = 0;
        search: for (List<Integer> indices : d.values()) {
            if (indices.size() < 3) {
                continue;
            }
            int diff = indices.get(1) - indices.get(0);
            for (int i = 1; i < indices.size(); ++i) {
                if (indices.get(i) - indices.get(i - 1) != diff) {
                    continue search;
                }
            }
            ++res;
        }
        return res;

    }

    // 4050. 得到恰好 N 分的最少天数 (Minimum Days to Score Exactly N Points)
    private int[] memo4050;

    public int minDays(int n) {
        this.memo4050 = new int[n + 1];
        return dfs4050(n) - 1;

    }

    private int dfs4050(int i) {
        if (i == 0) {
            return 0;
        }
        if (memo4050[i] != 0) {
            return memo4050[i];
        }
        int res = Integer.MAX_VALUE / 2;
        int d = 1;
        int s = 1;
        while (s <= i) {
            res = Math.min(res, dfs4050(i - s) + d + 1);
            s += ++d;
        }
        return memo4050[i] = res;
    }

    // 4052. 行列循环移位 (Cyclically Shift Rows and Columns)
    public int[][] cyclicShift(int n, int[][] grid, int[] rowShift, int[] colShift) {
        for (int i = 0; i < n; ++i) {
            int[] row = new int[n];
            int shift = rowShift[i];
            for (int j = 0; j < n; ++j) {
                row[(j - shift + n) % n] = grid[i][j];
            }
            grid[i] = row;
        }
        for (int j = 0; j < n; ++j) {
            int[] col = new int[n];
            int shift = colShift[j];
            for (int i = 0; i < n; ++i) {
                col[(i - shift + n) % n] = grid[i][j];
            }
            for (int i = 0; i < n; ++i) {
                grid[i][j] = col[i];
            }
        }
        return grid;

    }

    // 4056. 统计相交区间对 I (Number of Intersecting Interval Pairs I)
    // 4057. 统计相交区间对 II (Number of Intersecting Interval Pairs II)
    public long countIntersectingIntervals(int[][] intervals) {
        Arrays.sort(intervals, new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                return Integer.compare(o1[1], o2[1]);
            }

        });
        long res = 0L;
        for (int i = 0; i < intervals.length; ++i) {
            int l = intervals[i][0];
            res += i - lowerBound4057(intervals, l, i - 1);
        }
        return res;

    }

    private int lowerBound4057(int[][] intervals, int l, int i) {
        int left = 0;
        int right = i;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (intervals[mid][1] >= l) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        return right + 1;
    }

    // 4058. 一个子数组循环移动后的最大脉冲值 (Maximum Pulse Value After One Subarray Rotation)
    private long[][][] memo4058;
    private int n4058;
    private int[] nums4058;

    public long maxValue(int[] nums) {
        this.n4058 = nums.length;
        for (int i = 1; i < n4058; i += 2) {
            nums[i] *= -1;
        }
        this.nums4058 = nums;
        this.memo4058 = new long[n4058][3][2];
        for (long[][] r : memo4058) {
            for (long[] c : r) {
                Arrays.fill(c, Long.MIN_VALUE / 2);
            }
        }
        return dfs4058(0, 0, 0);

    }

    private long dfs4058(int i, int j, int k) {
        if (i == n4058) {
            if (j == 0 || j == 2) {
                return 0L;
            }
            return Long.MIN_VALUE / 2;
        }
        if (memo4058[i][j][k] != Long.MIN_VALUE / 2) {
            return memo4058[i][j][k];
        }
        long res = dfs4058(i + 1, j, k) + (j == 0 || j == 2 ? nums4058[i] : -nums4058[i]);
        if (j == 0 || j == 1 && (k != (i & 1))) {
            res = Math.max(res, dfs4058(i + 1, j + 1, i & 1) - nums4058[i]);
        }
        return memo4058[i][j][k] = res;
    }

    // 4061. 皇后到达目标格子的最少移动步数 (Minimum Queen Moves to Reach Target)
    public int minQueenMoves(int[] source, int[] target) {
        int sx = source[0];
        int sy = source[1];
        int tx = target[0];
        int ty = target[1];
        if (sx == tx && sy == ty) {
            return 0;
        }
        if (sx == tx || sy == ty || sx + sy == tx + ty || sx - sy == tx - ty) {
            return 1;
        }
        return 2;

    }

    // 4062. 成对操作转化数组 (Transform Array Using Pair Operations)
    public boolean canTransform(int[] source, int[] target) {
        long s = 0;
        for (int x : source) {
            s += x;
        }
        long t = 0;
        for (int x : target) {
            t += x;
        }
        return s == t;

    }

    // 4063. 至多一次取反能被 K 整除的最长子数组 I (Longest Subarray Divisible by K with At Most One
    // Negation I)
    public int longestSubarray(int[] nums, int k) {
        int n = nums.length;
        int res = check4063(nums, k);
        for (int i = 0; i < n; ++i) {
            nums[i] *= -1;
            res = Math.max(res, check4063(nums, k));
            nums[i] *= -1;
        }
        return res;
    }

    private int check4063(int[] nums, int k) {
        Map<Integer, Integer> pos = new HashMap<>();
        pos.put(0, -1);
        int res = 0;
        int s = 0;
        for (int i = 0; i < nums.length; ++i) {
            s = ((s + nums[i]) % k + k) % k;
            if (!pos.containsKey(s)) {
                pos.put(s, i);
            } else {
                res = Math.max(res, i - pos.get(s));
            }
        }
        return res;
    }

    // 4065. 移除不同值重排数组 (Rearrange Array by Removing Distinct Values)
    public int[] rearrangeArray(int[] nums) {
        int n = nums.length;
        int[] cnts = new int[101];
        for (int x : nums) {
            ++cnts[x];
        }
        int[] res = new int[n];
        int i = 0;
        while (i < n) {
            for (int x = 1; x <= 100; ++x) {
                if (cnts[x] > 0) {
                    res[i++] = x;
                    --cnts[x];
                }
            }
        }
        return res;

    }

    // 4066. 至多一次替换后的最大相邻相等元素对数 (Maximum Equal Adjacent Pairs After at Most One
    // Replacement)
    public int maxEqualAdjacentPairs(int[] nums) {
        int base = 0;
        Map<Long, Integer> cnt = new HashMap<>();

        for (int i = 1; i < nums.length; i++) {
            int x = nums[i - 1];
            int y = nums[i];
            if (x == y) {
                base++;
            } else {
                // 把 (x,y) 和 (y,x) 都统一为 (x,y)
                if (x > y) {
                    int tmp = x; // 交换 x 和 y
                    x = y;
                    y = tmp;
                }
                // 统计相邻且不相等的数对个数
                long key = (long) x << 32 | y;
                cnt.merge(key, 1, Integer::sum); // cnt[key]++
            }
        }

        int maxCnt = cnt.isEmpty() ? 0 : Collections.max(cnt.values());
        return base + maxCnt;
    }

    // 4067. 数对和受限的最长子数组 (Longest Subarray With Restricted Pair Sums)
    public int maxSubarray(int[] nums) {
        int mx = 0;
        for (int x : nums) {
            mx = Math.max(mx, x);
        }

        int[] cntS = new int[mx * 2 + 1];
        int[] cntD = new int[mx + 1];
        int left = 0;
        int ans = 0;

        // 枚举有效子数组的右端点为 i，那么左端点 left 最小是多少？
        for (int i = 0; i < nums.length; i++) {
            int x = nums[i];

            // x 进入窗口前，先判断：
            // 如果窗口中有两数之和等于 x，或者两数之差等于 x，那么必须缩小窗口
            while (cntS[x] > 0 || cntD[x] > 0) {
                int y = nums[left];
                left++;
                for (int j = left; j < i; j++) {
                    int z = nums[j];
                    cntS[y + z]--;
                    cntD[Math.abs(y - z)]--;
                }
            }

            // 用子数组 [left, i] 的长度更新答案的最大值
            ans = Math.max(ans, i - left + 1);

            // 元素 x 进入窗口
            for (int j = left; j < i; j++) {
                int y = nums[j];
                cntS[x + y]++;
                cntD[Math.abs(x - y)]++;
            }
        }

        return ans;
    }

    // 4070. 拨号的最少旋转次数 I (Minimum Rotations to Dial a Number I)
    public int minRotations(String s) {
        int res = 0;
        int pre = 0;
        for (char x : s.toCharArray()) {
            int cur = x - '0';
            int d = Math.abs(cur - pre);
            res += Math.min(d, 10 - d);
            pre = cur;
        }
        return res;

    }

    // 4071. 拨号的最少旋转次数 II (Minimum Rotations to Dial a Number II)
    public int minRotations(int n, String s) {
        int[] suf = new int[n];
        int last = 0;
        int _s = 0;
        for (int i = n - 1; i >= 0; --i) {
            int cur = s.charAt(i) - '0';
            int d = Math.abs(cur - last);
            _s += Math.min(d, 10 - d);
            suf[i] = _s;
            last = cur;
        }
        int res = suf[0];
        int pre = 0;
        last = 0;
        int d_1 = Math.min(Math.abs(s.charAt(n - 1) - '0'), 10 - Math.abs(s.charAt(n - 1) - '0'));
        for (int i = 0; i < n - 1; ++i) {
            int cur = s.charAt(i) - '0';
            int d = Math.abs(cur - last);
            pre += Math.min(d, 10 - d);
            res = Math.min(res, pre + suf[i + 1] - d_1
                    + Math.min(Math.abs(s.charAt(i) - s.charAt(n - 1)), 10 - Math.abs(s.charAt(i) - s.charAt(n - 1))));
            last = cur;
        }
        return res;
    }

    // 4072. 一次删除后的最大交替子数组和 (Maximum Alternating Subarray Sum With One Deletion)
    public long maxAlternatingSum(int[] nums) {
        int n = nums.length;
        long[][][] memo = new long[n][2][2];
        for (long[][] mat : memo) {
            mat[0][0] = mat[0][1] = mat[1][0] = mat[1][1] = Long.MIN_VALUE;
        }

        long ans = Long.MIN_VALUE;
        for (int i = 0; i < n; i++) {
            ans = Math.max(ans, Math.max(dfs4072(i, 0, 0, nums, memo), dfs4072(i, 1, 0, nums, memo)));
        }
        return ans;
    }

    // 只需在 1186 的基础上增加参数 rev
    private long dfs4072(int i, int j, int rev, int[] nums, long[][][] memo) {
        if (i == nums.length) { // 子数组至少要有一个数，不合法
            return Long.MIN_VALUE / 2; // 除 2 防止负数相加溢出
        }
        if (memo[i][j][rev] != Long.MIN_VALUE) {
            return memo[i][j][rev]; // 之前计算过
        }

        int x = rev == 0 ? nums[i] : -nums[i];
        if (j == 0) {
            return memo[i][j][rev] = Math.max(dfs4072(i + 1, 0, rev ^ 1, nums, memo), 0) + x;
        }
        return memo[i][j][rev] = Math.max(dfs4072(i + 1, 1, rev ^ 1, nums, memo) + x,
                dfs4072(i + 1, 0, rev, nums, memo));
    }

    // 4083. 使相邻元素按位异或非零的最少删除次数 (Minimum Deletions to Make Array Sharp)
    public int minDeletions(int[] nums) {
        int res = 0;
        for (int i = 1; i < nums.length; ++i) {
            if (nums[i] == nums[i - 1]) {
                ++res;
            }
        }
        return res;

    }

    // 4084. 有向网格中的最后访问单元格 (Last Visited Cell in a Directional Grid)
    private record Pair4084(int dx, int dy) {
    }

    public int[] lastVisitedCell(char[][] grid) {
        int m = grid.length;
        int n = grid[0].length;
        int lastX = 0;
        int lastY = 0;
        Map<Character, Pair4084> dirMap = new HashMap<>();
        dirMap.put('U', new Pair4084(-1, 0));
        dirMap.put('D', new Pair4084(1, 0));
        dirMap.put('L', new Pair4084(0, -1));
        dirMap.put('R', new Pair4084(0, 1));

        Set<Pair4084> vis = new HashSet<>();
        vis.add(new Pair4084(lastX, lastY));
        while (true) {
            int x = lastX + dirMap.get(grid[lastX][lastY]).dx;
            int y = lastY + dirMap.get(grid[lastX][lastY]).dy;
            if (x < 0 || x >= m || y < 0 || y >= n || !vis.add(new Pair4084(x, y))) {
                return new int[] { lastX, lastY };
            }
            lastX = x;
            lastY = y;
        }
    }

    // 4085. 找到颜色树的根 (Find Root of a Colored Tree)
    public int findColoredRoot(int[][] edges, String colors) {
        int n = colors.length();
        Map<Character, Integer> colorMap = new HashMap<>();
        colorMap.put('R', 0);
        colorMap.put('B', 1);
        colorMap.put('W', 2);
        List<Integer>[] g = new ArrayList[n];
        Arrays.setAll(g, o -> new ArrayList<>());
        boolean[] legal = new boolean[n];
        Arrays.fill(legal, true);
        for (int[] edge : edges) {
            int u = edge[0];
            int v = edge[1];
            g[u].add(v);
            g[v].add(u);
        }
        for (int i = 0; i < n; ++i) {
            if (g[i].size() > 2) {
                legal[i] = false;
                continue;
            }
            int nxtColor = (colorMap.get(colors.charAt(i)) + 1) % 3;
            for (int v : g[i]) {
                if (colorMap.get(colors.charAt(v)) != nxtColor) {
                    legal[i] = false;
                    break;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            if (legal[i] && check4085(colorMap, colors, g, i, -1)) {
                return i;
            }
        }
        return -1;

    }

    private boolean check4085(Map<Character, Integer> colorMap, String colors, List<Integer>[] g, int x, int fa) {
        if (g[x].size() > 3) {
            return true;
        }
        int nxtColor = (colorMap.get(colors.charAt(x)) + 1) % 3;
        for (int y : g[x]) {
            if (y == fa) {
                continue;
            }
            if (colorMap.get(colors.charAt(y)) != nxtColor) {
                return false;
            }
            if (!check4085(colorMap, colors, g, y, x)) {
                return false;
            }
        }
        return true;
    }

    // 4078. 连续三项斐波那契数之和 (Three Fibonacci Sum)
    public boolean threeFibonacciSum(int n) {
        if (n % 2 == 1) {
            return false;
        }
        n >>= 1;
        int a = 0;
        int b = 1;
        while (b <= n) {
            int c = a + b;
            if (c == n) {
                return true;
            }
            a = b;
            b = c;
        }
        return false;

    }

    // 4079. 选择质数子集 I (Prime Subset Selection I)
    public List<Integer> maxPrimes(int n, int s) {
        boolean[] isPrime = new boolean[n + 1];
        Arrays.fill(isPrime, true);
        for (int i = 2; i * i <= n; ++i) {
            if (isPrime[i]) {
                for (int j = i * i; j <= n; j += i) {
                    isPrime[j] = false;
                }
            }
        }
        List<Integer> primes = new ArrayList<>();
        for (int i = 2; i <= n; ++i) {
            if (isPrime[i]) {
                primes.add(i);
            }
        }
        List<Integer> res = new ArrayList<>();
        int sum = 0;
        for (int p : primes) {
            if (sum + p > s) {
                break;
            }
            res.add(p);
            sum += p;
        }
        return res;

    }

    // 4080. 设计公交车座位预订系统 (Design Bus Seat Booking System)
    class BusBooking {
        private int[][] seats;
        private int actTot;
        private int minTot;

        public BusBooking(int n) {
            this.seats = new int[n + 1][4];

        }

        public void toggle(String seat) {
            int r = Integer.parseInt(seat.substring(1));
            int c = seat.charAt(0) - 'A';
            if (seats[r][c] != 0) {
                actTot -= seats[r][c];
                seats[r][c] = 0;
                --minTot;
            } else {
                if (c == 1 || c == 2 || c == 0 && seats[r][1] == 0 || c == 3 && seats[r][2] == 0) {
                    seats[r][c] = 1;
                } else {
                    seats[r][c] = 3;
                }
                actTot += seats[r][c];
                ++minTot;
            }
        }

        public int getTotalTime() {
            return actTot;

        }

        public int getMinTime() {
            return minTot;
        }
    }

    // 3942. 排序排列的最少操作数 (Minimum Operations to Sort a Permutation)
    public int minOperations(int[] nums) {
        int n = nums.length;
        if (n == 1) {
            return 0;
        }
        int id0 = -1;
        int idn_1 = -1;
        for (int i = 0; i < n; ++i) {
            if (nums[i] == 0) {
                id0 = i;
            }
            if (nums[i] == n - 1) {
                idn_1 = i;
            }
        }
        boolean inc = true;
        boolean dec = true;
        for (int i = 0; i < n - 1; ++i) {
            int j = (i + id0) % n;
            if (nums[j] > nums[(j + 1) % n]) {
                inc = false;
            }
            int k = (i + idn_1) % n;
            if (nums[k] < nums[(k + 1) % n]) {
                dec = false;
            }
        }
        if (!inc && !dec) {
            return -1;
        }
        if (inc) {
            return Math.min(id0, n - id0 + 2);
        }
        return Math.min(id0 + 2, n - id0);
    }

    // 4074. 和为目标值的最大乘积对 (Maximum Product Pair With Target Sum)
    public int[] maxProductPair(int[] nums, int target) {
        Map<Integer, Integer> pos = new HashMap<>();
        int mxMul = Integer.MIN_VALUE;
        int[] res = { -1, -1 };
        for (int i = 0; i < nums.length; ++i) {
            if (pos.containsKey(target - nums[i]) && nums[i] != target - nums[i]
                    && nums[i] * (target - nums[i]) > mxMul) {
                mxMul = nums[i] * (target - nums[i]);
                if (nums[i] > target - nums[i]) {
                    res[0] = i;
                    res[1] = pos.get(target - nums[i]);
                } else {
                    res[0] = pos.get(target - nums[i]);
                    res[1] = i;
                }
            }
            pos.put(nums[i], i);
        }
        return res;
    }

    // 4088. 峰值与谷值的差 (Difference Between Peaks and Valleys)
    public int peakValleyDifference(int[] nums) {
        int res = 0;
        for (int i = 1; i < nums.length - 1; i++) {
            if (nums[i] > nums[i - 1] && nums[i] > nums[i + 1]) {
                res += nums[i];
            } else if (nums[i] < nums[i - 1] && nums[i] < nums[i + 1]) {
                res -= nums[i];
            }
        }
        return res;

    }

    // 4089. 统计宽界子数组的数目 (Count Subarrays With Loose Bounds)
    public long countSubarrays(int[] nums, int minK, int maxK) {
        long res = 0L;
        int cnt = 0;
        for (int x : nums) {
            if (x < minK || x > maxK) {
                cnt = 0;
                continue;
            }
            ++cnt;
            res += cnt;
        }
        return res;

    }

    // 4090. 统计神奇子字符串对 I (Count Magical Substring Pairs I)
    // 4091. 统计神奇子字符串对 II (Count Magical Substring Pairs II)
    public long countMagicalPairs(String s) {
        int m = 0;
        for (char x : s.toCharArray()) {
            m |= 1 << (x - 'a');
        }
        long res = 0L;
        for (int c = 1; c <= Integer.bitCount(m); ++c) {
            int[] left = checkLeft(s, c);
            res += checkRight(s, c, left);
        }
        return res;

    }

    private int[] checkLeft(String s, int c) {
        int n = s.length();
        int[] left = new int[n];

        int[] cnts0 = new int[26];
        int c0 = 0;
        int j0 = 0;

        int[] cnts1 = new int[26];
        int c1 = 0;
        int j1 = 0;
        for (int i = 0; i < n; ++i) {
            int id = s.charAt(i) - 'a';
            ++cnts0[id];
            ++cnts1[id];
            if (cnts0[id] == 1) {
                ++c0;
            }
            if (cnts1[id] == 1) {
                ++c1;
            }
            while (c0 >= c) {
                id = s.charAt(j0) - 'a';
                --cnts0[id];
                if (cnts0[id] == 0) {
                    --c0;
                }
                ++j0;
            }
            while (c1 > c) {
                id = s.charAt(j1) - 'a';
                --cnts1[id];
                if (cnts1[id] == 0) {
                    --c1;
                }
                ++j1;
            }
            left[i] = j0 - j1;
        }
        return left;
    }

    private long checkRight(String s, int c, int[] left) {
        int n = s.length();
        int[] cnts0 = new int[26];
        int c0 = 0;
        int j0 = n - 1;

        int[] cnts1 = new int[26];
        int c1 = 0;
        int j1 = n - 1;
        long res = 0L;
        for (int i = n - 1; i >= 1; --i) {
            int id = s.charAt(i) - 'a';
            ++cnts0[id];
            ++cnts1[id];
            if (cnts0[id] == 1) {
                ++c0;
            }
            if (cnts1[id] == 1) {
                ++c1;
            }
            while (c0 >= c) {
                id = s.charAt(j0) - 'a';
                --cnts0[id];
                if (cnts0[id] == 0) {
                    --c0;
                }
                --j0;
            }
            while (c1 > c) {
                id = s.charAt(j1) - 'a';
                --cnts1[id];
                if (cnts1[id] == 0) {
                    --c1;
                }
                --j1;
            }
            res += (j1 - j0) * (long) left[i - 1];
        }
        return res;
    }

    // 4075. 最长有韧性的子数组 I (Longest Resilient Subarray I)
    // 4076. 最长有韧性的子数组 II (Longest Resilient Subarray II)
    public int resilientSubarray(int[] nums, int k) {
        int n = nums.length;
        int res = 0;
        int pre = 0;
        int j = -1;
        for (int i = 0; i < n; ++i) {
            pre = (pre + nums[i]) % k;
            if (pre == nums[i] % k) {
                res = Math.max(res, i - j);
            }
            if (i == n - 1 || nums[i] % k != nums[i + 1] % k) {
                pre = 0;
                j = i;
            }
        }
        return res;

    }

    // 4092. 二进制位得分 (Binary Digit Score)
    public int calculateScore(int a, int b) {
        int s1 = Integer.bitCount(a);
        int s2 = Integer.bitCount(b);
        if (s1 >= s2) {
            return s1 * s2;
        }
        return s2 / s1;

    }

    // 4093. 至多 K 次数字重排后的最大和 (Maximize Sum After At Most K Digit Rearrangements)
    public long maximizeSum(int[] nums, int k) {
        int n = nums.length;
        Integer[] idx = IntStream.range(0, n).boxed().toArray(Integer[]::new);
        int[] a = new int[n];
        for (int i = 0; i < n; ++i) {
            int x = nums[i];
            int[] cnts = new int[10];
            while (x > 0) {
                ++cnts[x % 10];
                x /= 10;
            }
            int t = 0;
            for (int j = 9; j >= 0; --j) {
                while (cnts[j]-- > 0) {
                    t = t * 10 + j;
                }
            }
            a[i] = t;
        }
        Arrays.sort(idx, new Comparator<Integer>() {

            @Override
            public int compare(Integer o1, Integer o2) {
                int d1 = a[o1] - nums[o1];
                int d2 = a[o2] - nums[o2];
                if (d1 != d2) {
                    return Integer.compare(d2, d1);
                }
                return Integer.compare(nums[o2], nums[o1]);
            }

        });
        long res = 0L;
        for (int id : idx) {
            if (k-- > 0) {
                res += a[id];
            } else {
                res += nums[id];
            }
        }
        return res;

    }

    // 4081. 选择质数子集 II (Prime Subset Selection II)
    private int[][] memo_4081;
    private int[][] memo2_4081;
    private List<Integer> a4081;
    private int s4081;
    private int _s4081;
    private List<Integer> res4081;

    public List<Integer> maxPrimeSubset(int n, int s) {
        this.s4081 = s;
        this.a4081 = new ArrayList<>();
        boolean[] p = new boolean[n + 1];
        Arrays.fill(p, true);
        for (int i = 2; i <= n; ++i) {
            if (p[i]) {
                for (int j = i * i; j <= n; j += i) {
                    p[j] = false;
                }
            }
        }
        for (int i = 2; i <= n; ++i) {
            if (p[i]) {
                a4081.add(i);
            }
        }
        this.memo_4081 = new int[a4081.size()][s + 1];
        for (int[] r : memo_4081) {
            Arrays.fill(r, -1);
        }
        this._s4081 = dfs_4081(0, 0);
        if (_s4081 == 0) {
            return new ArrayList<>();
        }
        this.memo2_4081 = new int[a4081.size()][s + 1];
        for (int[] r : memo2_4081) {
            Arrays.fill(r, -1);
        }
        int _d = dfs2_4081(0, 0);
        this.res4081 = new ArrayList<>();
        makeAns(0, 0, 0);
        return res4081;

    }

    private void makeAns(int i, int j, int k) {
        if (i == a4081.size()) {
            return;
        }
        if (j + a4081.get(i) <= _s4081 && dfs_4081(i, j) == dfs_4081(i + 1, j + a4081.get(i))
                && dfs2_4081(i, j) == dfs2_4081(i + 1, j + a4081.get(i)) + 1) {
            res4081.add(a4081.get(i));
            makeAns(i + 1, j + a4081.get(i), k + 1);
            return;
        }
        makeAns(i + 1, j, k);

    }

    private int dfs2_4081(int i, int j) {
        if (i == a4081.size()) {
            return j == _s4081 ? 0 : Integer.MAX_VALUE / 2;
        }
        if (memo2_4081[i][j] != -1) {
            return memo2_4081[i][j];
        }
        int res = dfs2_4081(i + 1, j);
        if (j + a4081.get(i) <= _s4081) {
            res = Math.min(res, dfs2_4081(i + 1, j + a4081.get(i)) + 1);
        }
        return memo2_4081[i][j] = res;
    }

    private int dfs_4081(int i, int j) {
        if (i == a4081.size()) {
            return j;
        }
        if (memo_4081[i][j] != -1) {
            return memo_4081[i][j];
        }
        int res = dfs_4081(i + 1, j);
        if (j + a4081.get(i) <= s4081) {
            res = Math.max(res, dfs_4081(i + 1, j + a4081.get(i)));
        }
        return memo_4081[i][j] = res;
    }

    // 4094. 统计频次阶梯子数组的数目 I (Count Frequency Staircase Subarrays I)
    public int countStaircase(int[] nums) {
        int n = nums.length;
        int res = 0;
        for (int i = 0; i < n; ++i) {
            int k = 0;
            Map<Integer, Integer> valToPos = new HashMap<>();
            Map<Integer, Integer> valToCnt = new HashMap<>();
            for (int j = i; j < n; ++j) {
                int x = nums[j];
                if (!valToPos.containsKey(x)) {
                    valToPos.put(x, ++k);
                }
                valToCnt.merge(x, 1, Integer::sum);
                // k种元素应该有数组元素的个数为 (1 + k) * k / 2 个
                if (n - i < (1 + k) * k / 2) {
                    break;
                }
                // 第k个首次出现的元素应该最多只有k个
                if (valToCnt.get(x) > valToPos.get(x)) {
                    break;
                }
                if ((1 + k) * k / 2 == j - i + 1) {
                    ++res;
                }
            }
        }
        return res;

    }

    // 4097. 合并整数后的最小值 (Minimum Value of Merged Integers)
    public int minMergedInteger(int[] nums) {
        int res = Integer.MAX_VALUE;
        for (int i = 0; i < nums.length; i += 2) {
            String s = String.valueOf(nums[i]) + String.valueOf(nums[i + 1]);
            res = Math.min(res, Integer.parseInt(s));
        }
        return res;
    }

    // 4098. 最小化 GCD 连通数组的最大值 (Minimize the Maximum Value of GCD-Connected Array)
    public long minimumMaxValue(int n, int index, int value) {
        if (value == 1) {
            return -1;
        }
        boolean prime = true;
        int min_fac = -1;
        for (int i = 2; i <= Math.sqrt(value); ++i) {
            if (value % i == 0) {
                prime = false;
                min_fac = i;
                break;
            }
        }
        if (min_fac == -1) {
            min_fac = value;
        }
        if (prime && index > 0 || !prime && (value - min_fac) / 2 < index) {
            return -1;
        }
        long res = (long) value + min_fac;
        res += (long) (n - index - 2) * 2;
        return res;

    }

    // 4100. 平衡异或路径的最小开销 (Minimum Cost Path With Even XOR Parity)
    public int minActivationCost(int[][] edges, int[] values) {
        int n = values.length;
        int res = Integer.MAX_VALUE;
        int[] mn = new int[n];
        Arrays.fill(mn, Integer.MAX_VALUE);
        for (int[] edge : edges) {
            int x = edge[0];
            int y = edge[1];
            int vx = Integer.bitCount(values[x]) % 2;
            int vy = Integer.bitCount(values[y]) % 2;
            int c = edge[2];
            if (vx == vy) {
                res = Math.min(res, c);
            } else {
                int center = vx == 0 ? x : y;
                res = (int) Math.min(res, c + (long) mn[center]);
                mn[center] = (int) Math.min((long) mn[center], c);
            }

        }
        return res < Integer.MAX_VALUE ? res : -1;

    }

    // 4100. 平衡异或路径的最小开销 (Minimum Cost Path With Even XOR Parity)
    private List<int[]>[] g4100;
    private int[] values4100;
    private int res4100;

    public int minActivationCost2(int[][] edges, int[] values) {
        this.values4100 = values;
        int n = values.length;
        this.g4100 = new ArrayList[n];
        Arrays.setAll(g4100, o -> new ArrayList<>());
        for (int[] edge : edges) {
            int u = edge[0];
            int v = edge[1];
            int c = edge[2];
            g4100[u].add(new int[] { v, c });
            g4100[v].add(new int[] { u, c });
        }
        this.res4100 = Integer.MAX_VALUE;
        dfs4100(0, -1, 0);
        return res4100 < Integer.MAX_VALUE ? res4100 : -1;
    }

    private long[] dfs4100(int x, int fa, int p_ones) {
        int p_val = Integer.bitCount(values4100[x]) % 2;
        p_ones ^= p_val;
        long[] min_cost = new long[2];
        Arrays.fill(min_cost, Integer.MAX_VALUE);
        min_cost[p_ones] = 0;

        for (int[] nxt : g4100[x]) {
            int y = nxt[0];
            int c = nxt[1];
            if (y == fa) {
                continue;
            }
            long[] mn = dfs4100(y, x, p_ones);
            mn[0] += c;
            mn[1] += c;
            res4100 = (int) Math.min(res4100, (long) min_cost[0] + mn[p_val]);
            res4100 = (int) Math.min(res4100, (long) min_cost[1] + mn[p_val ^ 1]);
            min_cost[0] = Math.min((long) min_cost[0], mn[0]);
            min_cost[1] = Math.min((long) min_cost[1], mn[1]);
        }
        return min_cost;
    }

    // 4099. 将锁定数组排序的最少操作次数 (Minimum Operations to Sort With Locked Indices)
    public int minOperations(int[] nums, int[] locked, int k) {
        int n = nums.length;
        int i = 0;
        int res = 0;
        while (i < n) {
            if (nums[i] == i + 1) {
                ++i;
                continue;
            }
            int j = i;
            int mx = -1;
            while (j < n && j != mx) {
                if (locked[j] == 1) {
                    if (k == 0) {
                        return -1;
                    }
                    --k;
                    ++res;
                }
                res += check4099(nums, i, j);
                mx = Math.max(mx, nums[j++]);
            }
            i = j;
        }
        return res;

    }

    private int check4099(int[] nums, int i, int j) {
        int res = 0;
        for (int k = i; k < j; ++k) {
            if (nums[k] > nums[j]) {
                ++res;
            }
        }
        return res;
    }

    // 1882. 使用服务器处理任务 (Process Tasks Using Servers)
    public int[] assignTasks(int[] servers, int[] tasks) {
        int n = servers.length;
        int m = tasks.length;
        int[] res = new int[m];
        PriorityQueue<int[]> idle = new PriorityQueue<>(new Comparator<int[]>() {

            @Override
            public int compare(int[] o1, int[] o2) {
                if (o1[0] != o2[0]) {
                    return Integer.compare(o1[0], o2[0]);
                }
                return Integer.compare(o1[1], o2[1]);

            }

        });
        for (int i = 0; i < n; ++i) {
            // 服务器权重，服务器下标
            idle.offer(new int[] { servers[i], i });
        }
        //
        PriorityQueue<long[]> busy = new PriorityQueue<>(new Comparator<long[]>() {

            @Override
            public int compare(long[] o1, long[] o2) {
                return Long.compare(o1[0], o2[0]);
            }

        });
        long now = 0L;
        for (int i = 0; i < m; ++i) {
            now = Math.max(now, i);
            while (!busy.isEmpty() && busy.peek()[0] <= now) {
                int p = (int) busy.poll()[1];
                idle.offer(new int[] { servers[p], p });
            }
            if (idle.isEmpty()) {
                now = busy.peek()[0];
                while (!busy.isEmpty() && busy.peek()[0] <= now) {
                    int p = (int) busy.poll()[1];
                    idle.offer(new int[] { servers[p], p });
                }
            }
            int[] cur = idle.poll();
            busy.offer(new long[] { now + tasks[i], cur[1] });
            res[i] = cur[1];
        }
        return res;
    }

    // 4106. 找出两个字符串的不匹配片段 (Find Mismatched Segments Between Two Strings)
    public List<List<String>> findMismatchedSegments(String s1, String s2) {
        List<List<String>> res = new ArrayList<>();
        int i = 0;
        int n = s1.length();
        while (i < n) {
            if (s1.charAt(i) == s2.charAt(i)) {
                ++i;
                continue;
            }
            int j = i;
            while (j < n && s1.charAt(j) != s2.charAt(j)) {
                ++j;
            }
            res.add(List.of(s1.substring(i, j), s2.substring(i, j)));
            i = j;
        }
        return res;

    }

    // 4107. 统计有效后缀排序的数量 I (Count Valid Suffix Sorts I)
    public int countSuffix(int[] nums, int[] target) {
        int n = nums.length;
        int left = n;
        for (int i = 0; i < n; ++i) {
            if (nums[i] != target[i]) {
                left = i;
                break;
            }
        }
        int res = 0;
        Map<Integer, Integer> diff = new HashMap<>();
        for (int i = n - 1; i >= 0; --i) {
            if (i < n - 1 && target[i] < target[i + 1]) {
                break;
            }
            diff.merge(nums[i], 1, Integer::sum);
            diff.merge(target[i], -1, Integer::sum);
            if (diff.getOrDefault(nums[i], 0) == 0) {
                diff.remove(nums[i]);
            }
            if (diff.getOrDefault(target[i], 0) == 0) {
                diff.remove(target[i]);
            }
            if (diff.size() == 0 && i <= left) {
                ++res;
            }
        }
        return res;

    }

    // 4102. 统计有效子字符串 I (Count Valid Substrings I)
    public long countValidSubstrings(String s) {
        int n = s.length();
        int last = 0;
        long res = 0L;
        for (int i = 2; i < n; ++i) {
            if (s.charAt(i) == 'c' && s.charAt(i - 1) == 'b' && s.charAt(i - 2) == 'a') {
                last = i - 1;
            }
            res += last;
        }
        return (long) (n + 1) * n / 2 - res;

    }

    // 4103. 按类型和颜色删除元素 (Remove Elements by Type and Color)
    public boolean canRemoveAll(int[] types, int[] colors, int[] groupSize) {
        Deque<int[]> q = new ArrayDeque<>();
        q.add(new int[] { -1, 0, 0 });
        for (int i = 0; i < types.length; ++i) {
            if (q.peekLast()[0] == types[i] && q.peekLast()[1] == colors[i]) {
                ++q.peekLast()[2];
            } else {
                q.addLast(new int[] { types[i], colors[i], 1 });
            }
            if (groupSize[q.peekLast()[0]] == q.peekLast()[2]) {
                q.pollLast();
            }
        }
        return q.size() == 1;

    }

    // 4104. 统计有效子字符串 II (Count Valid Substrings II)
    public long countValidSubstrings4104(String s) {
        long res = 0L;
        int last_a = -1;
        int last_ab = -1;
        int last_abc = -1;
        for (int i = 0; i < s.length(); ++i) {
            if (s.charAt(i) == 'a') {
                last_a = i;
            } else if (s.charAt(i) == 'b') {
                last_ab = last_a;
            } else {
                last_abc = last_ab;
            }
            res += i - last_abc;
        }
        return res;

    }

    // 4111. 统计一致子数组数目 I (Count Consistent Subarrays I)
    public int countConsistent(int[] nums) {
        int n = nums.length;
        int res = 0;
        for (int i = 0; i < n; ++i) {
            int _and = -1;
            int _min = Integer.MAX_VALUE;
            for (int j = i; j < n; ++j) {
                _min = Math.min(_min, nums[j]);
                _and &= nums[j];
                if (_min == _and) {
                    ++res;
                }
            }
        }
        return res;

    }

    // 4112. 将子树置零后的最大得分 (Maximize Score After Zeroing Subtrees)
    public int maxScore(int[] parent, int[] op, int[] score) {
        int n = score.length;
        List<Integer>[] g = new ArrayList[n];
        Arrays.setAll(g, o -> new ArrayList<>());
        for (int i = 1; i < n; ++i) {
            g[parent[i]].add(i);
        }
        return dfs4112(0, score, op, g);

    }

    private int dfs4112(int x, int[] score, int[] op, List<Integer>[] g) {
        int s = score[x];
        int min = Integer.MAX_VALUE;
        for (int y : g[x]) {
            int cur = dfs4112(y, score, op, g);
            min = Math.min(min, cur);
            s += cur;
        }
        if (op[x] == 1) {
            if (min < Integer.MAX_VALUE) {
                s -= min;
            }
        } else if (min < 0) {
            s -= min;
        }
        return s;
    }

    // 4113. 整除和博弈 (Game of Divisible Sums)
    private long[][] memo4113;
    private int n4113;
    private int[] nums4113;

    public long maxDifference(int[] nums) {
        this.n4113 = nums.length;
        this.nums4113 = nums;
        this.memo4113 = new long[n4113][2];
        for (long[] r : memo4113) {
            Arrays.fill(r, Long.MAX_VALUE / 2);
        }
        return dfs4113(0, 0);

    }

    private long dfs4113(int i, int j) {
        if (i == n4113) {
            return 0L;
        }
        if (memo4113[i][j] != Long.MAX_VALUE / 2) {
            return memo4113[i][j];
        }
        long res = j == 0 ? Long.MIN_VALUE : Long.MAX_VALUE;
        long s = 0L;
        for (int k = i; k < Math.min(n4113, i + 2); ++k) {
            s += j == 0 ? nums4113[k] : -nums4113[k];
            if (s % 3 == 0) {
                if (j == 0) {
                    res = Math.max(res, dfs4113(k + 1, j ^ 1) + s);
                } else {
                    res = Math.min(res, dfs4113(k + 1, j ^ 1) + s);
                }
            } else {
                if (j == 0) {
                    res = Math.max(res, dfs4113(k + 1, j) + s);
                } else {
                    res = Math.min(res, dfs4113(k + 1, j) + s);
                }
            }
        }

        return memo4113[i][j] = res;

    }

    // 4116. 下雨天安排伞 (Assign Umbrella on Rainy Days)
    public String[] assignUmbrella(int[] rain) {
        int n = rain.length;
        String[] res = new String[n];
        int cntAlice = 0;
        int cntBob = 0;
        for (int i = 0; i < n; ++i) {
            if (rain[i] == 1) {
                if (i < n - 1 && rain[i + 1] == 1) {
                    if (cntBob < cntAlice) {
                        ++cntBob;
                        res[i] = "Bob";
                    } else {
                        ++cntAlice;
                        res[i] = "Alice";
                    }
                } else {
                    ++cntBob;
                    res[i] = "Bob";
                }
            } else {
                res[i] = "None";
            }
        }
        return res;

    }

    // 4117. 求和操作以后的最小极差 (Minimum Range After Sum Operations)
    public int minRange(int a, int b, int c) {
        List<Integer> list = new ArrayList<>();
        list.add(a);
        list.add(b);
        list.add(c);
        Collections.sort(list);
        return Math.min(list.get(2) - list.get(0), list.get(1));

    }

    // 4120. 统计优势元素的数量 (Count Dominant Elements)
    public int countDominantElements(int[] nums) {
        int n = nums.length;
        int res = 0;
        for (int i = 0; i < n; ++i) {
            int cnt = Math.max(1, (i - 1 >= 0 ? 1 : 0) + (i + 1 < n ? 1 : 0));
            int s = (i - 1 >= 0 ? nums[i - 1] : 0) + (i + 1 < n ? nums[i + 1] : 0);
            if (s <= cnt * nums[i]) {
                ++res;
            }
        }
        return res;

    }

    // 4122. 信号激活的最早时刻 (Earliest Signal Activation Times)
    public long[] earliestActivationTimes(int n, int[][] edges, int[] requiredSignals) {
        List<int[]>[] g = new ArrayList[n];
        requiredSignals[0] = 1;
        Arrays.setAll(g, o -> new ArrayList<>());
        for (int[] e : edges) {
            int u = e[0];
            int v = e[1];
            int delay = e[2];
            g[u].add(new int[] { v, delay });
        }
        long[] dis = new long[n];
        Arrays.fill(dis, -1L);
        dis[0] = 0L;
        Queue<long[]> q = new PriorityQueue<>(new Comparator<long[]>() {

            @Override
            public int compare(long[] o1, long[] o2) {
                return Long.compare(o1[0], o2[0]);

            }

        });

        // t, x
        q.offer(new long[] { 0L, 0 });
        while (!q.isEmpty()) {
            long[] cur = q.poll();
            long t = cur[0];
            int x = (int) cur[1];
            if (--requiredSignals[x] != 0) {
                continue;
            }
            dis[x] = t;
            for (int[] nxt : g[x]) {
                int y = nxt[0];
                int delay = nxt[1];
                q.offer(new long[] { t + delay, y });
            }

        }
        return dis;
    }

    // 4121. 使数组中所有元素相等的最小成本 (Minimum Cost to Make All Array Elements Equal)
    public long minCost(int[] nums) {
        int n = nums.length;
        int i = 0;
        long res = Long.MAX_VALUE;
        while (i < n) {
            int j = i;
            while (j < n && nums[j] == nums[i]) {
                ++j;
            }
            int l = i;
            int r = j - 1;
            if (l == r && (l == 0 || r == n - 1)) {
                i = j;
                continue;
            }

            long cur = 0L;
            if (l > 0) {
                cur += (long) nums[l] * l;
            }
            if (r < n - 1) {
                cur += (long) nums[r] * (n - r - 1);
            }
            res = Math.min(res, cur);
            if (res == 0L) {
                break;
            }
            i = j;
        }
        return res;
    }

    // 4123. 删除数组的最小代价 (Minimum Cost to Delete Array)
    public long minCost4123_1(int[] nums) {
        int n = nums.length;
        long res = nums[0] + nums[n - 1];
        nums[0] = Integer.MAX_VALUE;
        nums[n - 1] = Integer.MAX_VALUE;
        Arrays.sort(nums);
        for (int i = 0; i < n; i += 2) {
            long s = (long) nums[i] + nums[i + 1];
            if (s >= 0) {
                break;
            }
            res += s;
        }
        return res;

    }

    // 4123. 删除数组的最小代价 (Minimum Cost to Delete Array)
    public long minCost4123_2(int[] nums) {
        int n = nums.length;
        long res = nums[0] + nums[n - 1];
        int maxNeg = Integer.MIN_VALUE;
        int minPos = Integer.MAX_VALUE;
        int cntNeg = 0;
        for (int i = 1; i < n - 1; ++i) {
            if (nums[i] < 0) {
                maxNeg = Math.max(maxNeg, nums[i]);
                cntNeg ^= 1;
                res += nums[i];
            } else {
                minPos = Math.min(minPos, nums[i]);
            }
        }
        if (cntNeg == 0) {
            return res;
        }
        return Math.min(res - maxNeg, res + minPos);
    }

    // 4123. 删除数组的最小代价 (Minimum Cost to Delete Array)
    private long[][] memo4123;
    private int n4123;
    private int[] nums4123;

    public long minCost4123_3(int[] nums) {
        this.n4123 = nums.length;
        this.memo4123 = new long[n4123][2];
        for (long[] r : memo4123) {
            Arrays.fill(r, Long.MAX_VALUE / 2);
        }
        this.nums4123 = nums;
        return nums[0] + nums[n4123 - 1] + dfs4123(1, 0);
    }

    private long dfs4123(int i, int j) {
        if (i == n4123 - 1) {
            return j == 0 ? 0L : Long.MAX_VALUE / 2;
        }
        if (memo4123[i][j] != Long.MAX_VALUE / 2) {
            return memo4123[i][j];
        }
        return memo4123[i][j] = Math.min(dfs4123(i + 1, j), dfs4123(i + 1, j ^ 1) + nums4123[i]);
    }

    // 4125. 找出镜像例外 (Find the Mirror Exception)
    public int findMirrorException(int[] nums) {
        Set<Integer> s = new HashSet<>();
        for (int x : nums) {
            s.add(x);
        }
        for (int x : s) {
            int rev = 0;
            int c = x;
            while (x != 0) {
                int m = x % 10;
                rev = rev * 10 + m;
                x /= 10;
            }
            if (!s.contains(rev)) {
                return c;
            }
        }
        return -1;

    }

    // 4126. 统计有效的 K 距离字符串数目 (Count Valid K-Distance Strings)
    public int countValidStrings(int n, int k) {
        final int MOD = (int) (1e9 + 7);
        return (int) (pow4126(26, k) * pow4126(25, n - k) % MOD);
    }

    private long pow4126(int a, int b) {
        if (b == 0) {
            return 1L;
        }
        long res = pow4126(a, b >> 1);
        final int MOD = (int) (1e9 + 7);
        res = res * res % MOD;
        if ((b & 1) != 0) {
            res = res * a % MOD;
        }
        return res;
    }

    // 4127. 最大广告牌收益 (Maximum Billboard Revenue)
    private int[] revenue4127;
    private int boost4127;
    private int[] a_4127;
    private int[] a2_4127;
    private long[][] memo4127;

    public long maxRevenue(int[] positions, int[] revenue, int gap, int boost) {
        int n = positions.length;
        this.revenue4127 = revenue;
        this.boost4127 = boost;
        this.a_4127 = new int[n];
        this.a2_4127 = new int[n];
        Arrays.fill(a_4127, -1);
        Arrays.fill(a2_4127, -1);
        int j = 0;
        int j2 = 0;
        for (int i = 0; i < n; ++i) {
            while (positions[i] - positions[j] >= gap) {
                ++j;
            }
            a_4127[i] = j - 1;
            while (positions[i] - positions[j2] >= gap * 2) {
                ++j2;
            }
            a2_4127[i] = j2 - 1;
        }
        this.memo4127 = new long[n][3];
        for (long[] r : memo4127) {
            Arrays.fill(r, -1L);
        }
        return Math.max(dfs4127(n - 1, 0), dfs4127(n - 1, 1));

    }

    private long dfs4127(int i, int j) {
        if (i < 0) {
            return 0L;
        }
        if (memo4127[i][j] != -1L) {
            return memo4127[i][j];
        }
        long res = dfs4127(i - 1, j);
        if (j == 0 || j == 2) {
            res = Math.max(res, dfs4127(a_4127[i], j) + revenue4127[i]);
        }
        if (j == 0 || j == 1) {
            res = Math.max(res, dfs4127(a2_4127[i], j + 1) + (long) revenue4127[i] * Math.max(1, j * boost4127));
        }
        return memo4127[i][j] = res;
    }

    // 4130. 获得糖果需要的时间 (Time Needed to Receive Candy)
    public int candyDistribution(int numAdults, int numChildren) {
        ++numChildren;
        int res = 0;
        while (numChildren > 0) {
            int min_ = Math.min(4, numAdults);
            numAdults -= min_;

            int add_ = 12 - min_;
            numChildren -= add_;
            if (numChildren <= 0) {
                break;
            }
            res += 5;
        }
        return res;

    }

    // 4131. 解密消息 (Decrypt the Message)
    public String decryptMessage(String s) {
        StringBuilder res = new StringBuilder();
        String[] split = s.split(" ");
        for (String item : split) {
            if (!res.isEmpty()) {
                res.append(" ");
            }
            int id = item.indexOf("#");
            int shift = 26 - Integer.parseInt(item.substring(id + 1)) % 26;
            for (char c : item.substring(0, id).toCharArray()) {
                res.append((char) (((c - 'a' + shift) % 26) + 'a'));
            }
        }
        return res.toString();

    }

    // 4134. K 步数组模拟 (K-Step Array Simulation)
    public int[] simulateArray(int[] nums, int k) {
        int n = nums.length;
        while (k-- > 0) {
            int[] update = new int[n];
            for (int i = 0; i < n; ++i) {
                int add = 0;
                if (i + 1 < n && nums[i] <= nums[i + 1]) {
                    --add;
                }
                if (i - 1 >= 0 && nums[i] > nums[i - 1]) {
                    ++add;
                }
                update[i] = nums[i] + add;
            }
            nums = update;
        }
        return nums;

    }

    // 4135. 到达目标单元格的最少步数 (Minimum Steps to Target Cell)
    public int minStepsToTarget(int[][] grid, int[] target) {
        Deque<int[]> q = new ArrayDeque<>();
        int m = grid.length;
        int n = grid[0].length;
        int[][] dis = new int[m][n];
        for (int[] r : dis) {
            Arrays.fill(r, -1);
        }
        dis[target[0]][target[1]] = 0;
        q.offer(new int[] { target[0], target[1] });
        int[][] dirs = { { -1, 0 }, { 0, 1 }, { 1, 0 }, { 0, -1 } };
        while (!q.isEmpty()) {
            int[] cur = q.poll();
            int x = cur[0];
            int y = cur[1];
            int step = dis[x][y];
            for (int i = 0; i < 4; ++i) {
                int dx = dirs[i][0];
                int dy = dirs[i][1];
                int open = (grid[x][y] >> i) & 1;
                if (open == 1) {
                    int nx = x + dx;
                    int ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= m || ny >= n) {
                        return step + 1;
                    }
                    if (dis[nx][ny] == -1) {
                        dis[nx][ny] = step + 1;
                        q.offer(new int[] { nx, ny });
                    }
                }
            }
        }
        return -1;

    }

    // 4136. 使数组变为回文数组的最少操作次数 ( Minimum Operations to Make Array Palindromic)
    public int minOperations4136(int[] nums) {
        int id = 0;
        Map<Integer, Integer> map = new HashMap<>();
        for (int i = 0; i < nums.length / 2; ++i) {
            int x1 = nums[i];
            int x2 = nums[nums.length - i - 1];
            if (x1 != x2) {
                if (!map.containsKey(x1)) {
                    map.put(x1, id++);
                }
                if (!map.containsKey(x2)) {
                    map.put(x2, id++);
                }
            }
        }
        Union4136 u = new Union4136(id);
        for (int i = 0; i < nums.length / 2; ++i) {
            int x1 = nums[i];
            int x2 = nums[nums.length - i - 1];
            if (x1 != x2) {
                u.union(map.get(x1), map.get(x2));
            }
        }
        return id - u.getSize();

    }

    public class Union4136 {
        private int[] parent;
        private int[] rank;
        private int size;

        public Union4136(int n) {
            this.parent = new int[n];
            this.rank = new int[n];
            this.size = n;
            for (int i = 0; i < n; ++i) {
                parent[i] = i;
                rank[i] = 1;
            }
        }

        public int getRoot(int x) {
            if (parent[x] == x) {
                return x;
            }
            return parent[x] = getRoot(parent[x]);
        }

        public boolean isConnected(int x, int y) {
            return getRoot(x) == getRoot(y);
        }

        public void union(int x, int y) {
            int rootX = getRoot(x);
            int rootY = getRoot(y);
            if (rootX == rootY) {
                return;
            }
            --size;
            if (rank[rootX] < rank[rootY]) {
                parent[rootX] = rootY;
            } else {
                parent[rootY] = rootX;
                if (rank[rootX] == rank[rootY]) {
                    ++rank[rootX];
                }
            }
        }

        public int getSize() {
            return size;
        }
    }

    // 4132. 重新排列有效前缀和 (Valid Prefix Sum Rearrangement)
    public int[] rearrangeArray(int[] nums, long k) {
        int n = nums.length;
        Arrays.sort(nums);
        long s = 0L;
        for (int i = 0; i < n; ++i) {
            s += nums[i];
            if (s < k) {
                continue;
            }
            if (s == k) {
                if (i == n - 1 || nums[0] == nums[n - 1]) {
                    return new int[0];
                }
                if (nums[i] == nums[n - 1]) {
                    int tmp = nums[0];
                    nums[0] = nums[i];
                    nums[i] = tmp;
                }
                int tmp = nums[i];
                nums[i] = nums[n - 1];
                nums[n - 1] = tmp;
            }
            break;
        }
        return nums;

    }

    // 4132. 重新排列有效前缀和 (Valid Prefix Sum Rearrangement)
    public int[] rearrangeArray2(int[] nums, long k) {
        int n = nums.length;
        int min_i = -1;
        long mn = Long.MAX_VALUE;
        for (int i = 0; i < n; ++i) {
            if (nums[i] < mn) {
                mn = nums[i];
                min_i = i;
            }
        }

        int tmp = nums[0];
        nums[0] = nums[min_i];
        nums[min_i] = tmp;

        int max_i = -1;
        long mx = 0L;

        for (int i = 0; i < n; ++i) {
            if (nums[i] > mx) {
                mx = nums[i];
                max_i = i;
            }
        }

        tmp = nums[n - 1];
        nums[n - 1] = nums[max_i];
        nums[max_i] = tmp;

        long s = 0L;
        for (int i = 0; i < n; ++i) {
            s += nums[i];
            if (s < k) {
                continue;
            }
            if (s == k) {
                if (i == n - 1 || nums[0] == nums[n - 1]) {
                    return new int[0];
                }
                if (nums[i] == nums[n - 1]) {
                    tmp = nums[0];
                    nums[0] = nums[i];
                    nums[i] = tmp;
                }
                tmp = nums[i];
                nums[i] = nums[n - 1];
                nums[n - 1] = tmp;
            }
            break;
        }
        return nums;

    }

    // 4139. 质数差的最长子序列 I (Longest Subsequence With Prime Differences I)
    public int longestGoodSubsequence(int[] nums) {
        return (nums.length + 1) / 2;
    }

    // 4140. 统计数位和相等且满足下标间距的数对 (Count Pairs With Equal Digit Sum and Index Gap)
    public long countPairs(int[] nums, int d) {
        Map<Integer, List<Integer>> map = new HashMap<>();
        for (int i = 0; i < nums.length; ++i) {
            int s = 0;
            int x = nums[i];
            while (x != 0) {
                s += x % 10;
                x /= 10;
            }
            map.computeIfAbsent(s, o -> new ArrayList<>()).add(i);
        }
        long res = 0L;
        for (List<Integer> list : map.values()) {
            int j = 0;
            for (int x : list) {
                while (x - list.get(j) >= d) {
                    ++j;
                }
                res += j;
            }
        }
        return res;

    }

    // 4141. 质数差的最长子序列 II (Longest Subsequence With Prime Differences II)
    public int longestGoodSubsequence4141(int[] nums) {
        // 把下面代码放在构造方法中只初始化一次可通过
        int MX = 10_000_001;
        boolean[] isPrime = new boolean[MX];
        boolean initialized = false;
        Arrays.fill(isPrime, true);
        isPrime[0] = isPrime[1] = false;
        for (int i = 2; i * i < MX; i++) {
            if (isPrime[i]) {
                for (int j = i * i; j < MX; j += i) {
                    isPrime[j] = false;
                }
            }
        }
        // 把上面代码放在构造方法中只初始化一次可通过
        int n = nums.length;
        int[] f = new int[n];
        int ans = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < i; j++) {
                if (isPrime[Math.abs(nums[i] - nums[j])]) {
                    f[i] = Math.max(f[i], f[j]);
                }
            }
            f[i]++;
            ans = Math.max(ans, f[i]);
        }
        return ans;
    }

    // 4142. 最小平衡分割点 (Smallest Balanced Split Queries)
    public int[] balancedSplits(String s, String[] queries) {
        int n = s.length();
        int[] pre = new int[n];
        int mask = 0;
        for (int i = 0; i < n; ++i) {
            mask |= 1 << (s.charAt(i) - 'a');
            pre[i] = mask;
        }
        mask = 0;
        int[] suf = new int[n + 1];
        for (int i = n - 1; i >= 0; --i) {
            mask |= 1 << (s.charAt(i) - 'a');
            suf[i] = mask;
        }
        // 最多仅有26*26种可能，但最多会查询10**5次，加缓存可避免重复运算
        int[] memo = new int[676];
        Arrays.fill(memo, n);
        int[] res = new int[queries.length];
        for (int i = 0; i < queries.length; ++i) {
            int l = queries[i].charAt(1) - 'a';
            int lw = (1 << (l + 1)) - 1;
            int r = queries[i].charAt(0) - 'a';
            int rw = (1 << r) - 1;
            int w = rw ^ lw;
            if (memo[r * 26 + l] == n) {
                memo[r * 26 + l] = check4142(w, pre, suf);
            }
            res[i] = memo[r * 26 + l];
        }
        return res;

    }

    private int check4142(int w, int[] pre, int[] suf) {
        int left = 0;
        int right = pre.length - 1;
        while (left <= right) {
            int mid = left + ((right - left) >> 1);
            if (Integer.bitCount(pre[mid] & w) >= Integer.bitCount(suf[mid + 1] & w)) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        if (right + 1 < pre.length && Integer.bitCount(pre[right + 1] & w) == Integer.bitCount(suf[right + 2] & w)) {
            return right + 1;
        }
        return -1;
    }

    // 3872. 替换最多一个元素后的最长等差子数组 (Longest Arithmetic Sequence After Changing At Most
    // One Element)
    public int longestArithmetic(int[] nums) {
        int n = nums.length;
        if (n <= 3) {
            return n;
        }
        int[] left = new int[n];
        for (int i = 0; i < n; ++i) {
            if (i <= 1) {
                left[i] = i + 1;
            } else if (nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2]) {
                left[i] = left[i - 1] + 1;
            } else {
                left[i] = 2;
            }
        }
        if (left[n - 1] == n) {
            return n;
        }
        int[] right = new int[n];
        for (int i = n - 1; i >= 0; --i) {
            if (i >= n - 2) {
                right[i] = n - i;
            } else if (nums[i + 1] - nums[i] == nums[i + 2] - nums[i + 1]) {
                right[i] = right[i + 1] + 1;
            } else {
                right[i] = 2;
            }
        }
        int res = 0;
        for (int i = 0; i < n; ++i) {
            res = Math.max(res, left[i] + 1);
            res = Math.max(res, right[i] + 1);
            if (i == 0 || i == n - 1) {
                continue;
            }
            int d2 = nums[i + 1] - nums[i - 1];
            if (d2 % 2 != 0) {
                continue;
            }

            boolean okLeft = i > 1 && nums[i - 1] - nums[i - 2] == d2 / 2;
            boolean okRight = i < n - 2 && nums[i + 2] - nums[i + 1] == d2 / 2;
            if (okLeft && okRight) {
                res = Math.max(res, left[i - 1] + right[i + 1] + 1);
            } else if (okLeft) {
                res = Math.max(res, left[i - 1] + 2);
            } else if (okRight) {
                res = Math.max(res, right[i + 1] + 2);
            }
        }
        return res;
    }

    // 4144. 子数组极值比之和 I (Sum of Subarray Extremum Ratios I)
    public double extremumRatioSum(int[] nums) {
        double res = 0D;
        int n = nums.length;
        for (int i = 0; i < n; ++i) {
            int mx = 0;
            int mn = Integer.MAX_VALUE;
            for (int j = i; j < n; ++j) {
                mx = Math.max(mx, nums[j]);
                mn = Math.min(mn, nums[j]);
                res += (double) mx / mn;
            }
        }
        return res;

    }

    // 4145. 统计恰好两端等值子数组数目 (Count Subarrays With Exactly Two Equal Endpoints)
    public int countSubarrays(int[] nums) {
        int res = 0;
        Set<Integer> set = new HashSet<>();
        for (int x : nums) {
            if (!set.add(x)) {
                res += 1;
            }
        }
        return res;

    }

    // 4146. 切换和衰减惩罚下的最大得分 I (Maximum Score With Switching and Decay Penalties I)
    private int n4146;
    private int[][] events4146;
    private int[][] transitionCost4146;
    private int[] decay4146;
    private long[][][] memo4146;

    public long maxScore(int[][] events, int[][] transitionCost, int[] decay) {
        this.n4146 = events.length;
        this.events4146 = events;
        this.transitionCost4146 = transitionCost;
        this.decay4146 = decay;
        this.memo4146 = new long[n4146][3][n4146];
        for (long[][] r1 : memo4146) {
            for (long[] r2 : r1) {
                Arrays.fill(r2, Long.MIN_VALUE / 2);
            }
        }
        long res = Long.MIN_VALUE;
        for (int state = 0; state < 3; ++state) {
            res = Math.max(res, dfs4146(1, state, 1) + events[0][state]);
        }
        return res;

    }

    private long dfs4146(int i, int j, int k) {
        if (i == n4146) {
            return 0L;
        }
        if (memo4146[i][j][k] != Long.MIN_VALUE / 2) {
            return memo4146[i][j][k];
        }
        long res = Long.MIN_VALUE;
        for (int nxt = 0; nxt < 3; ++nxt) {
            if (j != nxt) {
                res = Math.max(res, dfs4146(i + 1, nxt, 1) + events4146[i][nxt] - transitionCost4146[j][nxt]);
            } else {
                res = Math.max(res, dfs4146(i + 1, nxt, k + 1) + events4146[i][nxt] - (long) decay4146[nxt] * k);
            }
        }
        return memo4146[i][j][k] = res;

    }

    // 4148. 字符总分 (Total Character Score)
    public int calculateScore(String word, String chars, int[] limits) {
        int[] cnts = new int[26];
        for (char c : word.toCharArray()) {
            ++cnts[c - 'a'];
        }
        int res = 0;
        for (int i = 0; i < chars.length(); ++i) {
            res += Math.min(limits[i], cnts[chars.charAt(i) - 'a']);
        }
        return res;

    }

    // 4149. 子数组极值比之和 III (Sum of Subarray Extremum Ratios III)
    public long extremumRatioSum4149(int[] nums) {
        long res = 0L;
        int cnt = 0;
        int pre = 0;
        for (int x : nums) {
            if (pre != x) {
                pre = x;
                cnt = 0;
            }
            res += ++cnt;
        }
        return res;

    }

    // 4150. 统计好数组的数目 (Count Good Arrays)
    private int[] nums4150;
    private int n4150;
    private int[][] memo4150;

    public int countGoodArrays(int[] nums) {
        this.nums4150 = nums;
        this.n4150 = nums.length;
        this.memo4150 = new int[n4150][101];
        for (int[] r : memo4150) {
            Arrays.fill(r, -1);
        }
        final int MOD = (int) (1e9 + 7);
        int res = 0;
        for (int i = 1; i <= nums[0]; ++i) {
            res += dfs4150(1, i);
            res %= MOD;
        }
        return res;
    }

    private int dfs4150(int i, int j) {
        if (i == n4150) {
            return 1;
        }
        if (memo4150[i][j] != -1) {
            return memo4150[i][j];
        }
        int res = 0;
        final int MOD = (int) (1e9 + 7);
        for (int k = Math.max(1, j - 1); k <= Math.min(nums4150[i], j + 1); ++k) {
            res += dfs4150(i + 1, k);
            res %= MOD;
        }
        return memo4150[i][j] = res;
    }

    // 2060. 同源字符串检测 (Check if an Original String Exists Given Two Encoded Strings)
    private int n1_2060;
    private int n2_2060;
    private char[] s1_2060;
    private char[] s2_2060;
    private Map<Group2060, Boolean> memo2060;

    private record Group2060(int i, int j, int d) {
    }

    public boolean possiblyEquals(String s1, String s2) {
        this.n1_2060 = s1.length();
        this.n2_2060 = s2.length();
        this.s1_2060 = s1.toCharArray();
        this.s2_2060 = s2.toCharArray();
        this.memo2060 = new HashMap<>();
        return dfs2060(0, 0, 0);

    }

    private boolean dfs2060(int i, int j, int d) {
        if (i == n1_2060 && j == n2_2060) {
            return d == 0;
        }
        Group2060 g = new Group2060(i, j, d);
        if (memo2060.containsKey(g)) {
            return memo2060.get(g);
        }
        if (i < n1_2060 && Character.isDigit(s1_2060[i])) {
            int k = i;
            int x = 0;
            while (k < n1_2060 && Character.isDigit(s1_2060[k])) {
                x = x * 10 + s1_2060[k] - '0';
                if (dfs2060(k + 1, j, d + x)) {
                    memo2060.put(g, true);
                    return memo2060.get(g);
                }
                ++k;
            }
            memo2060.put(g, false);
            return memo2060.get(g);

        }
        if (j < n2_2060 && Character.isDigit(s2_2060[j])) {
            int k = j;
            int x = 0;
            while (k < n2_2060 && Character.isDigit(s2_2060[k])) {
                x = x * 10 + s2_2060[k] - '0';
                if (dfs2060(i, k + 1, d - x)) {
                    memo2060.put(g, true);
                    return memo2060.get(g);
                }
                ++k;
            }
            memo2060.put(g, false);
            return memo2060.get(g);
        }
        if (d < 0) {
            return i < n1_2060 && dfs2060(i + 1, j, d + 1);
        }
        if (d > 0) {
            return j < n2_2060 && dfs2060(i, j + 1, d - 1);
        }
        return i < n1_2060 && j < n2_2060 && s1_2060[i] == s2_2060[j] && dfs2060(i + 1, j + 1, 0);
    }

    // 4153. 最大可达等级 (Maximum Reachable Level)
    public int maxLevel(int x, int fastRate, int slowRate, int t) {
        int need = Math.max(0, 70 - x) * fastRate;
        if (need > t) {
            return x + t / fastRate;
        }
        t -= need;
        x = Math.max(70, x);
        return Math.min(100, x + t / slowRate);
    }

    // 4154. 两个字符串的排列差 II (Permutation Difference Between Two Strings II)
    public long findPermutationDifference(String s, String t) {
        List<Integer>[] g = new ArrayList[26];
        Arrays.setAll(g, o -> new ArrayList<>());
        int n = s.length();
        for (int i = 0; i < n; ++i) {
            int id = s.charAt(i) - 'a';
            g[id].add(i);
        }
        long res = 0L;
        for (int i = n - 1; i >= 0; --i) {
            int id = t.charAt(i) - 'a';
            res += Math.abs(g[id].remove(g[id].size() - 1) - i);
        }
        return res;

    }
}
