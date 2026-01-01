import websockets
import websockets.exceptions
from websockets.exceptions import ConnectionClosed
import asyncio
import time
import random
import json
import src.config as cf
from concurrent.futures import ThreadPoolExecutor

max_retry_times = 40  # 最大重连次数
delay_local_train_timeout = (cf.delay_config['train_timeout'] -
                             cf.delay_config['down_timeout'] -
                             cf.delay_config['up_timeout'])  # 本地训练超时时间
dataset_size = random.randint(500, 5000)


# 初始化本地模型
def init_client():
    print("客户端模型创建完成...")


# 本地训练
async def local_train(ws):
    delay_local = (cf.client_config['local_update_number'] * dataset_size) / cf.client_config['computing_capability']
    # energy_consumption = 0

    connect_rate = random.uniform(0.0, 1.0)  # 传递链路通的概率, 大于为断
    psi_d_value = 0 if connect_rate >= cf.fl_config['fix_rho'] else 1

    if delay_local >= delay_local_train_timeout and psi_d_value == 1:
        print("本地训练超时")

    energy_consumption = cf.client_config['power_factor'] * (dataset_size ** 3) / (delay_local ** 2)
    print(f"本地训练完成，耗时：{delay_local}，能耗：{energy_consumption},当前数据集大小：{dataset_size}")

    msg = json.dumps({
        'type': 'local_train',
        'data': {
            'energy_consumption': energy_consumption,
            'delay_local': delay_local,
            'psi_d': psi_d_value
        }
    })
    await ws.send(msg)


async def send_select(ws):
    select_msg = {
        'type': 'select',
        'data': 'select'
    }
    await ws.send(json.dumps(select_msg))


# 客户端心跳
async def send_heartbeat(ws):
    heartbeat_msg = {
        'type': 'heartbeat',
    }
    await ws.send(json.dumps(heartbeat_msg))


async def main():
    global dataset_size
    uri = f"ws://localhost:8765"
    global max_retry_times
    while True:
        try:
            max_retry_times -= 1
            if max_retry_times <= 0:
                print("重连次数超过限制，客户端退出")
                return
            async with websockets.connect(uri) as ws:
                print("客户端连接成功")
                init_client()  # 初始化客户端
                max_retry_times = 10
                while True:
                    try:
                        message = await ws.recv()
                        msg = json.loads(message)
                        if msg['type'] == 'select':
                            print("收到服务器选择请求, 正在向服务器发送响应")
                            await send_select(ws)
                        elif msg['type'] == 'global_model':
                            dataset_size = random.randint(cf.fl_config['min_dataset_size'][msg['data']['current_min_size']], cf.fl_config['min_dataset_size'][-1])
                            print(f"收到服务器全局模型, 发送时间：{time.time()}, 开始训练本地模型")
                            await local_train(ws)
                        elif msg['type'] == 'heartbeat':
                            await send_heartbeat(ws)
                        elif msg['type'] == 'close':
                            print("收到服务端结束信号，训练完成")
                            break

                    except websockets.exceptions.ConnectionClosedError as error:
                        print(f"连接断开，正在重连... {error}")
                        break

                    except Exception as e:
                        print(f"处理消息时发生错误: {e}")
                        break
        except websockets.exceptions.ConnectionClosedError as error:
            print(f"连接断开，正在重连... {error}")
            time.sleep(1)
        except ConnectionClosed as e:
            print(f"无法连接到服务器: {e}")
        except Exception as e:
            print(f"发生其他异常: {e}")


def run_client():
    asyncio.run(main())


if __name__ == "__main__":
    try:
        with ThreadPoolExecutor(max_workers=25) as executor:
            for _ in range(25):
                executor.submit(run_client)
    except KeyboardInterrupt:
        print('客户端手动关闭')
