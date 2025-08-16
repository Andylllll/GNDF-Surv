import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import torch_geometric.nn as pyg_nn
from sklearn.neighbors import kneighbors_graph
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def loss_ic(y_true, y_pred):
    output_left = y_pred[:, 0]
    output_right = y_pred[:, 1]
    output_pred = y_pred[:, 2]
    status = y_true
    gLl = torch.exp(output_pred) * output_left
    gLr = torch.exp(output_pred) * output_right
    lik_ic = torch.exp(-gLl) - status * torch.exp(-gLr)
    eps = 1e-7
    lik_ic_nozeros = lik_ic[lik_ic > 0]
    loglik_ic = torch.sum(torch.log(lik_ic_nozeros + eps))

    return -loglik_ic


def bern(j, m, l, u, t):
    j_new = torch.tensor(j, dtype=torch.float32)
    m_new = torch.tensor(m, dtype=torch.float32)
    numerator = torch.exp(torch.lgamma(m_new + 1))
    denominator = torch.exp(torch.lgamma(j_new + 1)) * torch.exp(torch.lgamma(m_new - j_new + 1))
    probability = numerator / denominator
    BS = probability * ((t - l) / (u - l)) ** j_new * (torch.ones_like(m_new) - (t - l) / (u - l)) ** (m_new - j_new)
    return BS



class SemiParLayer(nn.Module):
    def __init__(self, output_dim, m, l, u):
        super(SemiParLayer, self).__init__()
        self.output_dim = output_dim
        self.m = m
        self.l = l
        self.u = u
        self.m_new = m + 1
        self.phi = nn.Parameter(torch.empty((output_dim, self.m_new)))
        nn.init.uniform_(self.phi)

    def forward(self, time):
        b = []
        for i in range(self.m_new):
            b_tmp = bern(i, self.m, self.l, self.u, time)
            b.append(b_tmp)
        b = torch.stack(b)
        b = b.transpose(0, 1)
        b = torch.squeeze(b)
        ep = torch.cumsum(torch.exp(self.phi), dim=1)
        gz = torch.matmul(b, ep.transpose(0,1))

        return gz

class NeuralDecisionTree(nn.Module):
    def __init__(self, num_classes, depth=3):
        super(NeuralDecisionTree, self).__init__()
        self.depth = depth
        self.num_leaves = 2 ** depth
        used_features_rate = 1.0

        self.num_used_features = int(2 ** depth * used_features_rate)
        one_hot = np.eye(2 ** depth)
        sampled_idx = np.random.choice(2 ** depth, self.num_used_features, False)
        self.register_buffer('feature_mask', torch.tensor(one_hot[sampled_idx].T, dtype=torch.float32))
        self.pi = nn.Parameter(torch.randn(self.num_leaves, num_classes))

        self.decision = nn.Sequential(
            nn.Linear(self.num_used_features, self.num_leaves),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = torch.matmul(x, self.feature_mask)

        decisions = self.decision(features).unsqueeze(-1)
        decisions = torch.cat([decisions, 1 - decisions], dim=-1)

        batch_size = x.size(0)
        mu = features[:, 1].view(batch_size, 1, 1)

        begin, end = 1, 2
        for level in range(self.depth):
            mu = features[:, begin:end].view(batch_size, -1, 1)
            mu = mu.repeat(1, 1, 2)
            level_dec = decisions[:, begin:end, :]
            mu = mu * level_dec
            begin = end
            end += 2 ** (level + 1)

        # Final combination
        mu = mu.view(batch_size, -1)
        probs = F.relu(self.pi)
        return torch.matmul(mu, probs)


class NeuralDecisionForest(nn.Module):
    def __init__(self, num_trees, depth,  num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.ensemble = nn.ModuleList([
            NeuralDecisionTree(num_classes, depth)
            for _ in range(num_trees)
        ])

    def forward(self, inputs):
        batch_size = inputs.size(0)
        outputs = torch.zeros((batch_size, self.num_classes), device=inputs.device)

        for tree in self.ensemble:
            outputs += tree(inputs)

        outputs /= len(self.ensemble)
        return outputs


class GNNLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, num_classes, num_trees = 1,depth=3, dropout_rate=0.3):
        super().__init__()
        self.conv1 = pyg_nn.GATConv(input_dim, hidden_dim, heads=2)
        self.bn1 = nn.BatchNorm1d(hidden_dim * 2)
        self.conv2 = pyg_nn.GATConv(hidden_dim * 2, latent_dim, heads=1)
        self.dropout = nn.Dropout(dropout_rate)
        self.dense = nn.Linear(latent_dim, 2 ** depth)
        self.ndtree = NeuralDecisionTree(num_classes, depth)
        self.forest = NeuralDecisionForest(num_trees, depth, num_classes)


    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = self.dense(x)
        x = self.forest(x)

        return x



class ICModel(nn.Module):
    def __init__(self, pred_dim, m, l=0, u=None, num_classes = 1,  gnn_input_dim=20, gnn_hidden_dim=8, gnn_latent_dim=8):
        super(ICModel, self).__init__()
        self.left_dim = 1
        self.right_dim = 1
        self.pred_dim = pred_dim

        self.gnn = GNNLayer(gnn_input_dim, gnn_hidden_dim, gnn_latent_dim, num_classes)
        self.semi_par_layer = SemiParLayer(1, m, l, u)

    def forward(self, left, right, pred, edge_index, gnn_x, indices):
        gnn_output = self.gnn(gnn_x, edge_index)
        gnn_output = gnn_output[indices]
        output_pred = gnn_output
        output_left = self.semi_par_layer(left)
        output_right = self.semi_par_layer(right)
        return torch.cat((output_left, output_right, output_pred), dim=1)

    def predict(self, left, right, pred, edge_index, gnn_x, indices):
        self.eval()
        with torch.no_grad():
            return self.forward(left, right, pred, edge_index, gnn_x, indices)


def generate_knn_graph(data, k):
    knn_graph = kneighbors_graph(data, n_neighbors=k, mode='connectivity', include_self=True)
    adj_matrix = knn_graph + knn_graph.T.multiply(knn_graph.T > knn_graph)  # 确保对称性
    adj_matrix.setdiag(1)
    rowsum = np.array(adj_matrix.sum(1))
    degree_mat_inv_sqrt = np.diag(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_matrix.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt)
    edge_index = adj_normalized.nonzero()
    return edge_index

def brier_ic_nn(model, left_new, right_new, x_new, edge_index, pred_input, btime=None, score_type='IBS'):
    N = left_new.size(0)
    intL = left_new
    intR = right_new
    times = torch.cat((intL, intR))
    if btime is None:
        btime = (intL.min(), intR.max())
    out_1 = model.predict(left_new, right_new, x_new, edge_index, pred_input, indices=range(N))
    out_2 = torch.cat((out_1[:, 0], out_1[:, 1]))
    S_times = torch.exp(-torch.matmul(torch.exp(out_1[:, 2].reshape(-1, 1)), out_2.reshape(1, -1))).transpose(0,1)
    if len(btime) < 1:
        raise ValueError("btime not given")
    if len(btime) != 2:
        raise ValueError("btime should be a vector of two indicating the range of the times")
    else:
        if btime[0] < times.min():
            print("Warning: btime[1] is smaller than min(times)")
        if btime[1] > times.max():
            print("Warning: btime[2] is larger than max(times)")
        btime = torch.unique(times[(times >= btime[0]) & (times <= btime[1])])
        btime = torch.sort(btime)[0]

    bsc = torch.zeros(len(times)).to(device)
    for i in range(len(times)):
        bsc_temp = torch.zeros(N).to(device)
        k = 0
        for j in range(N):
            St = S_times[i, j]
            if times[i] <= intL[j]:
                IY = 1
            elif times[i] > intR[j]:
                IY = 0
            else:
                Sr = S_times[N + j, j]
                Sl = S_times[j, j]
                if Sl != Sr:
                    IY = (St - Sr) / (Sl - Sr)
                else:
                    IY = None

            if IY is not None:
                k += 1
                bsc_temp[k - 1] = torch.square((IY - St))

        if k > 0:
            bsc[i] = bsc_temp[:k].mean()

    _, ot = torch.sort(times)
    ot = ot.to(device)
    ot = ot.flatten()
    bsc = bsc[ot]
    times = times[ot]

    first_occurrence_indices = {}
    lis = []
    for index, value in enumerate(times):
        if value.item() not in first_occurrence_indices:
            first_occurrence_indices[value.item()] = index
            lis.append(index)

    times = times[lis]
    bsc = bsc[lis]
    bsc = bsc[times <= btime.max()]

    if score_type == "IBS":
        idx = torch.arange(1, len(btime))
        RET = torch.matmul(torch.diff(btime), ((bsc[idx - 1] + bsc[idx]) / 2))
        if (btime.max() / btime[-2] > 1000 and bsc[-1] == 0):
            RET -= (btime[-1] - btime[-2]) * ((bsc[-1] + bsc[-2]) / 2)
            btime = btime[:-1]

        RET = RET / torch.diff(torch.tensor(btime[[0, -1]])).item()  # 计算归一化的 Brier 分数
        RET = {"integrated Brier score": RET.item()}
        RET['time'] = (btime[0].item(), btime[-1].item())
    elif score_type == "BS":
        RET = dict(zip(btime.tolist(), bsc.tolist()))
        RET['type'] = "Brier score"
    else:
        raise ValueError("unknown type of results")

    return RET


#dat = pd.read_csv()

indices = np.arange(len(dat))
train_idx, test_idx = train_test_split(indices, test_size=0.5, random_state=42)


scaler = StandardScaler()
train_features = dat.iloc[train_idx, 3:].values
scaler.fit(train_features)
scaled_features = scaler.transform(dat.iloc[:, 3:].values)

pred_input = torch.tensor(scaled_features, dtype=torch.float).to(device)
left_input = torch.tensor((dat["Left"].values-55), dtype=torch.float).to(device)
right_input = torch.tensor((dat["Right"].values-55), dtype=torch.float).to(device)
status_input = torch.tensor(dat["Status"].values, dtype=torch.float).to(device)


right_input[status_input == 0] = max(left_input) + 0.1
data_for_knn = scaled_features
edge_index = generate_knn_graph(data_for_knn, k=10)
edge_index = torch.tensor(edge_index, dtype=torch.long).to(device)
num_l = min(left_input).item()
num_u = max(right_input).item()
num_m = 3
batch_size = 128
num_epochs = 1500
num_classes = 1
best_loss = float('inf')
patience = 100
patience_counter = 0
min_delta = 0.001
gnn_hidden_dim = 16
gnn_latent_dim = 8
model = ICModel(
    pred_dim=scaled_features.shape[1],
    m=num_m,
    l=num_l,
    u=num_u,
    num_classes= num_classes,
    gnn_input_dim=scaled_features.shape[1],
    gnn_hidden_dim=gnn_hidden_dim,
    gnn_latent_dim=gnn_latent_dim
).to(device)


optimizer = optim.AdamW(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50)


best_loss = float('inf')
patience_counter = 0

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    permutation = torch.randperm(len(train_idx))

    for i in range(0, len(train_idx), batch_size):
        batch_indices = train_idx[permutation[i:i + batch_size]]

        batch_left = left_input[batch_indices]
        batch_right = right_input[batch_indices]
        batch_pred = pred_input[batch_indices]
        batch_status = status_input[batch_indices]

        optimizer.zero_grad()
        outputs = model(batch_left, batch_right, batch_pred, edge_index, pred_input, batch_indices)
        loss = loss_ic(batch_status, outputs)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * len(batch_indices)

    epoch_loss /= len(train_idx)
    scheduler.step(epoch_loss)

    if epoch_loss < best_loss - min_delta:
        best_loss = epoch_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}, Patience: {patience_counter}/{patience}')

    if patience_counter >= patience:
        print(f'Early stopping triggered at epoch {epoch + 1}!')
        break


model.load_state_dict(torch.load('best_model.pth'))


model.eval()
test_loss = 0.0
with torch.no_grad():
    for i in range(0, len(test_idx), batch_size):
        batch_indices = test_idx[i:i + batch_size]

        batch_left = left_input[batch_indices]
        batch_right = right_input[batch_indices]
        batch_pred = pred_input[batch_indices]
        batch_status = status_input[batch_indices]

        outputs = model(batch_left, batch_right, batch_pred, edge_index, pred_input, batch_indices)
        loss = loss_ic(batch_status, outputs)
        test_loss += loss.item() * len(batch_indices)

test_loss /= len(test_idx)
print(f'\nFinal Test Loss: {test_loss:.4f}')

train_brier = brier_ic_nn(model,
                          left_input[train_idx],
                          right_input[train_idx],
                          pred_input[train_idx],
                          edge_index,
                          pred_input)

test_brier = brier_ic_nn(model,
                         left_input[test_idx],
                         right_input[test_idx],
                         pred_input[test_idx],
                         edge_index,
                         pred_input)

print("\nTraining Brier Score:", train_brier)
print("Test Brier Score:", test_brier)

del model

