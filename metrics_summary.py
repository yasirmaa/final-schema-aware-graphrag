import json

with open('metrics_hybrid_latency_tokens.json', 'r') as f:
    data = json.load(f)

latencies = [item['latency_ms'] for item in data]
total_tokens_list = [item['total_tokens'] for item in data]

avg_latency = sum(latencies) / len(latencies)
avg_tokens = sum(total_tokens_list) / len(total_tokens_list)

print(f"Total records: {len(data)}")
print(f"Average latency: {avg_latency:.2f} ms")
print(f"Average total_tokens: {avg_tokens:.2f}")
print(f"\nDetail statistik latency:")
print(f"  Min: {min(latencies):.2f} ms")
print(f"  Max: {max(latencies):.2f} ms")
print(f"  Total: {sum(latencies):.2f} ms")
print(f"\nDetail statistik total_tokens:")
print(f"  Min: {min(total_tokens_list)}")
print(f"  Max: {max(total_tokens_list)}")
print(f"  Total: {sum(total_tokens_list)}")
