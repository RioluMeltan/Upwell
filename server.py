import logging, sys
import tensorflow as tf
from mcp.server.fastmcp import FastMCP

logging.basicConfig(level = logging.INFO, stream = sys.stderr)
logger = logging.getLogger(__name__)
mcp = FastMCP('Tool Server')

@mcp.tool(name = 'lstm_predict', description = "Uses Tensorflow's LSTM model to make a numerical prediction. Provide a dataset formatted as (batch_size, time_steps, features).")
def lstm_predict(): 
    
    train_data = []