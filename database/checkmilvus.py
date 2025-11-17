from pymilvus import connections, utility
connections.connect("default", host="127.0.0.1", port="19530")
print("Connected:", utility.get_server_version())