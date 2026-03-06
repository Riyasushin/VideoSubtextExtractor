#include <map>
#include <cstring>
#include <iostream>
#include <vector>
#include <algorithm>
#include <stack>
#include <queue>
#include <set>

using namespace std;

const int N = 200005;
int main() {
    int n, m;
    cin >> n >> m;
    vector<vector<int>> adj(n + 1);
    for (int i = 0; i < m; ++i) {
        int a, b;
        cin >> a >> b;
        adj[a].push_back(b);
        adj[b].push_back(a);
    }

    int components = 0;

    // mark[v] = 当前 BFS 层里 v 是否是“当前点”的 1 边邻居
    vector<char> mark(n + 1, 0);

    // S 里维护未被分配到任何连通块的点
    set<int> S;
    for (int i = 1; i <= n; ++i) {
        S.insert(i);
    }

    while (!S.empty()) {
        int root = *S.begin();
        S.erase(S.begin());
        components += 1;

        queue<int> q;
        q.push(root);
        while (!q.empty()) {
            int v = q.front();
            q.pop();

            for (int nb : adj[v]) {
                mark[nb] = 1;
            }

            auto it = S.begin();
            while (it != S.end()) {
                int u = *it;
                if (!mark[u]) {
                    q.push(u);
                    auto it2 = it;
                    ++it;
                    S.erase(it2);
                } else {
                    ++it;
                }
            }

            for (int nb : adj[v]) {
                mark[nb] = 0;
            }
        }
    }

    cout << components - 1 << '\n';
}