
# # 聚合模型
def AggregateModel(clients):
    avg_params = {}
    base_model = clients[0].Teacher_model
    for key in base_model.state_dict().keys():
        avg_params[key] = sum([client.Teacher_model.state_dict()[key] for client in clients]) / len(clients)
    return avg_params


