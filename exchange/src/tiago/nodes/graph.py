#!/usr/bin/env python3

from __future__ import annotations
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import rclpy
import duckdb as db
from pydantic import TypeAdapter
import time
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
from pathlib import Path
from utils.action import load_robot_config
from utils.sql_utils import *


class GraphNode(Node):
    """Advanced node for semantic graph management based on the DuckDB engine"""

    def __init__(self) -> None:
        super().__init__("graph_node")

        #############################
        # QualityOfService
        #############################
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_ALL,
            depth=10
        )
        
        #################
        # Callback Groups
        #################
        self.cb_group_sub = ReentrantCallbackGroup()
        self.cb_group_pub = MutuallyExclusiveCallbackGroup()

        ###################
        # Parameters
        ###################
        config = load_robot_config("vlm_call")["vlm_call_node"]   
        default_perception = config["perception_path"]
        
        self.declare_parameter("perception_path", default_perception)
        self.declare_parameter("log_file", ".log_db")

        self.base_dir = Path("db")
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.perception_path = Path(self.get_parameter("perception_path").value).expanduser().resolve()
        self.log_path = self.base_dir.joinpath(self.get_parameter("log_file").value).expanduser().resolve()
        self.log_stream = self.log_path.open("w")

        self.json_parser = TypeAdapter(list)

        ##############
        # DBMS
        ##############
        self.create_db()
        self.create_tables()
        self.inser_data()
        self.update_relationships()
        self.make_graph()
       
        ##############################
        # Subscribers  
        ##############################
        self.subscriber_db = self.create_subscription(
            String,
            "/dsql/query",
            self.callback_query,
            10,
            callback_group=self.cb_group_sub
        )

        ##############################
        # Publisher  
        ##############################
        self.publisher_db = self.create_publisher(
            String,
            "/db/response",
            qos,
            callback_group=self.cb_group_pub
        )
        
        self.get_logger().info("[Graph] - Graph DBMS system ready")
        
        # Period trigger to rebuild db and update the schema
        self.create_timer(128.0, self.callback_db)
    
    def callback_db(self):
        """Update db if the perception file has changed"""
        if self.need_update():
            self.drop_db() 
            self.create_db() 
            self.create_tables() 
            self.inser_data()
            self.update_relationships()
            self.make_graph()

    def callback_close(self):
        """Close the database connection when the node is shutting down"""
        self.drop_db()
        self.log_stream.close()

    def _wait_file(self):
        """Waits for the perception file to be available and updates the modification time"""
        path = self.perception_path  
        while not path.exists():
            time.sleep(1.0)
            self.get_logger().info(f"[Graph] - Waiting 1s {self.perception_path.name}")
        
        self.get_logger().info(f"[Graph] - Obtained {self.perception_path.name}")
        self.f_mtime = path.stat().st_mtime

    def need_update(self):
        """Checks if the perception file has been modified since the last check"""
        old_mtime = self.f_mtime
        self._wait_file()

        return old_mtime != self.f_mtime

    def create_tables(self):
        """Creates graph schema in Relational DB"""
        
        q = """
            -- 1. Creazione tabella nodi con ID intero
            CREATE SEQUENCE IF NOT EXISTS nodes_id_seq START 1;

            CREATE TABLE IF NOT EXISTS nodes (
                id BIGINT PRIMARY KEY DEFAULT nextval('nodes_id_seq'),
                label VARCHAR,
                color VARCHAR,
                material VARCHAR,
                shape VARCHAR,
                x DOUBLE,
                y DOUBLE,
                z DOUBLE,
                x_min DOUBLE,
                x_max DOUBLE,
                y_min DOUBLE,
                y_max DOUBLE,
                z_min DOUBLE,
                z_max DOUBLE,
                description VARCHAR,

                UNIQUE (x, y, z),
                UNIQUE (label)
            );

            CREATE TABLE IF NOT EXISTS edges (
                source_node_id BIGINT, 
                target_node_id BIGINT,
                label VARCHAR,
                spatial VARCHAR,
                semantic VARCHAR,
                description VARCHAR,

                
                FOREIGN KEY (source_node_id) REFERENCES nodes(id),
                FOREIGN KEY (target_node_id) REFERENCES nodes(id),
                PRIMARY KEY (source_node_id, target_node_id)
                
            );
        """
        try:
            self.conn.execute(q)
            self.get_logger().info("[Graph][DB][DDL] - Tables created")
        except Exception as e:
            self.get_logger().error(f"[Graph][DB][DDL] - Error: {str(e)}")
    
    def create_db(self):
        """Creates an in-memory DuckDB database connection"""
        self.conn = db.connect(':memory:')
    
    def drop_db(self):
        """Closes the DuckDB database connection"""
        self.conn.close()
        self.conn = None
        
    def inser_data(self):
        """Inserts data from the perception JSON file into the DuckDB database"""
        self._wait_file()
        q = """
        -- 3. Inserimento dei dati (omettiamo 'id' così DuckDB lo autoincrementa)
        INSERT INTO nodes (label, color, material, shape, x, y, z, x_min, x_max, y_min, y_max, z_min, z_max, description) 
        SELECT 
            label,
            color,
            material,
            shape,
            (bbox.x_min + bbox.x_max) / 2 AS x,
            (bbox.y_min + bbox.y_max) / 2 AS y,
            (bbox.z_min + bbox.z_max) / 2 AS z,
            bbox.x_min AS x_min,
            bbox.x_max AS x_max,
            bbox.y_min AS y_min,
            bbox.y_max AS y_max,
            bbox.z_min AS z_min,
            bbox.z_max AS z_max,
            description 
        FROM read_json_auto('{json_file_data}') ON CONFLICT DO NOTHING;
        """

        try:
            self.conn.execute(q.format(json_file_data=self.perception_path))
            self.get_logger().info("[Graph][DB][DML] - Insert data")
        except Exception as e:
            self.get_logger().error(f"[Graph][DB][DML] - Error: {str(e)}")  
    
    def close_logger(self):
        self.log_stream.close()

    def log_string(self, s):
        self.log_stream.write(s)
        self.log_stream.flush()
        self.get_logger().info(f"[Graph] - Logging string in {self.log_stream.name}")
        
    def callback_query(self, msg):
        """Executes a SQL query received in msg and publishes the result as JSON"""
        query = msg.data
        query = query.strip().rstrip(';')
        wrapped_query = f"SELECT json_group_array(t) FROM ({query}) t;"
        r = "[]"

        # Log the query for debugging purposes
        try:
            db_result = self.conn.execute(
                wrapped_query
            ).fetchone()[0]

            if db_result is None:
                self.get_logger().warning(f"[QL] - Empty response with query {query}")
            else:
                r = str(db_result)
        except db.Error as e:
            self.get_logger().error(f"[QL] - Error {e}, occured during the esecution of following query {query}")
            r = "[]"
        
        if r == "[]":
            self.get_logger().info("[DSQL][QL] - Fallback query enabled")
        
        response = String()
        response.data = r
        self.publisher_db.publish(response)
        parsed_data = self.json_parser.validate_json(r)
       
        # Log the query and its JSON response in a pretty format
        pretty_json = self.json_parser.dump_json(parsed_data, indent=4).decode("utf-8")
        log = f"<sql>{query}</sql>\n<responseJson>{pretty_json}</responseJson>"
        self.log_string(log)
        
    def update_relationships(self):
        """Generates and inserts edges into the DuckDB database based on spatial and semantic relationships"""
        try:
            generate_and_insert_edges(self.conn)
            self.get_logger().info("[Graph][DB][DML] - Generated relevant relationships")
        except Exception as e:
            self.get_logger().error(f"[Graph][DB][DML] - Error: {str(e)}")

    def make_graph(self):
        """Generates a graph representation of the nodes and edges in the DuckDB database"""
        try:
            nodes = self.conn.execute("SELECT id, label, x, y, z FROM nodes").df()
            edges = self.conn.execute("SELECT source_node_id, label, target_node_id FROM edges").df()
            
            generate_graph(nodes, edges, self.base_dir)
            self.get_logger().info("[Graph][QL] - Generated graph representation")
        except Exception as e:
            self.get_logger().error(f"[Graph][QL] - Error: {str(e)}")
            
          
def main():
    rclpy.init()
    node = GraphNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.callback_close()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()