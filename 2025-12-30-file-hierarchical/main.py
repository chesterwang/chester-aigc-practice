import os
import json
import numpy as np
from pathlib import Path
from huggingface_hub import InferenceClient
import requests
from sklearn.cluster import AgglomerativeClustering
import argparse
import time


def scan_directory(directory_path, include_hidden=False):
    """
    Scan a directory and extract all file names.

    Args:
        directory_path (str): Path to the directory to scan
        include_hidden (bool): Whether to include hidden files and directories

    Returns:
        list: List of file names (with relative paths)
    """
    file_names = []
    directory = Path(directory_path)

    for file_path in directory.rglob('*'):
        if file_path.is_file():
            # Check if the file or any parent directory is hidden
            is_hidden = any(part.startswith('.') for part in file_path.parts)
            if not include_hidden and is_hidden:
                continue

            # Get relative path from the root directory
            relative_path = file_path.relative_to(directory)
            file_names.append(str(relative_path))

    return file_names


def get_embeddings(file_names, model_name='BAAI/bge-large-zh-v1.5', api_token=None):
    """
    Generate embeddings for file names using Hugging Face Inference API.

    Args:
        file_names (list): List of file names
        model_name (str): Name of the model to use for embeddings
        api_token (str): Hugging Face API token (optional, will use environment variable if not provided)

    Returns:
        numpy.ndarray: Array of embeddings
    """
    print(f"Generating embeddings for {len(file_names)} file names using model: {model_name}")

    # Use the InferenceClient to access the API
    client = InferenceClient(
        model=model_name,
        token=api_token
    )

    embeddings = []

    # Process each file name individually to avoid API limits
    for i, file_name in enumerate(file_names):
        print(f"Processing {i+1}/{len(file_names)}: {file_name}")

        try:
            # Get embedding for the file name
            embedding = client.feature_extraction(file_name)
            embeddings.append(embedding)

            # Add a small delay to avoid rate limiting
            time.sleep(0.1)
        except Exception as e:
            print(f"Error processing '{file_name}': {e}")
            # Add a zero vector as a placeholder if there's an error
            if len(embeddings) > 0:
                embeddings.append([0.0] * len(embeddings[0]))
            else:
                # If this is the first item, we need to determine the embedding size
                # For BAAI/bge-large-zh-v1.5, the embedding size is typically 1024
                embeddings.append([0.0] * 1024)

    return np.array(embeddings)


def generate_cluster_tree(embeddings, max_clusters=50):
    """
    Generate hierarchical clustering tree structure for visualization.

    Args:
        embeddings (numpy.ndarray): Array of embeddings
        max_clusters (int): Maximum number of clusters

    Returns:
        dict: Tree structure information for visualization
    """
    from sklearn.cluster import AgglomerativeClustering
    from scipy.cluster.hierarchy import linkage, dendrogram
    import numpy as np

    # Determine the actual number of clusters (minimum of max_clusters and number of files)
    n_samples = len(embeddings)
    n_clusters = min(max_clusters, n_samples)

    if n_samples < 2:
        print("Not enough files to cluster. At least 2 files are needed for clustering.")
        return None

    if n_clusters < 2:
        print("Not enough clusters to form. At least 2 clusters are needed.")
        return None

    print(f"Generating hierarchical clustering tree with {n_samples} samples...")

    # Perform hierarchical clustering with full linkage information
    clustering_model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric='cosine',
        linkage='average'
    )

    # Fit the model to get cluster labels
    cluster_labels = clustering_model.fit_predict(embeddings)

    # Create tree structure for visualization
    tree_structure = {
        "num_samples": n_samples,
        "num_clusters": n_clusters,
        "cluster_labels": cluster_labels.tolist(),
        "children": clustering_model.children_.tolist() if hasattr(clustering_model, 'children_') else [],
        "distances": clustering_model.distances_.tolist() if hasattr(clustering_model, 'distances_') else []
    }

    return tree_structure, cluster_labels


def perform_hierarchical_clustering(embeddings, max_clusters=50):
    """
    Perform hierarchical clustering on embeddings.

    Args:
        embeddings (numpy.ndarray): Array of embeddings
        max_clusters (int): Maximum number of clusters

    Returns:
        tuple: (clustering_model, cluster_labels)
    """
    # Determine the actual number of clusters (minimum of max_clusters and number of files)
    n_samples = len(embeddings)
    n_clusters = min(max_clusters, n_samples)

    if n_samples < 2:
        print("Not enough files to cluster. At least 2 files are needed for clustering.")
        return None, None

    if n_clusters < 2:
        print("Not enough clusters to form. At least 2 clusters are needed.")
        return None, None

    print(f"Performing hierarchical clustering with {n_clusters} clusters...")

    # Use cosine similarity as the metric for clustering
    clustering_model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric='cosine',
        linkage='average'
    )

    cluster_labels = clustering_model.fit_predict(embeddings)

    return clustering_model, cluster_labels


def display_clusters(file_names, cluster_labels):
    """
    Display the clustering results.

    Args:
        file_names (list): List of file names
        cluster_labels (numpy.ndarray): Cluster labels for each file
    """
    # Group files by cluster
    clusters = {}
    for i, label in enumerate(cluster_labels):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append(file_names[i])

    # Display clusters
    print("\nClustering Results:")
    print("="*50)
    for cluster_id, files in clusters.items():
        print(f"\nCluster {cluster_id}: ({len(files)} files)")
        for file_name in files:
            print(f"  - {file_name}")


def save_clustering_results(file_names, cluster_labels, directory_path, tree_structure=None, output_dir="data"):
    """
    Save clustering results to a JSON file for visualization.

    Args:
        file_names (list): List of file names
        cluster_labels (numpy.ndarray): Cluster labels for each file
        directory_path (str): Path of the directory that was clustered
        tree_structure (dict): Tree structure information for hierarchical clustering
        output_dir (str): Directory to save the results (default: "data")
    """
    # Convert cluster_labels to Python native types to avoid JSON serialization issues
    cluster_labels_list = [int(label) for label in cluster_labels]
    
    # Group files by cluster
    clusters = {}
    for i, label in enumerate(cluster_labels_list):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append(file_names[i])

    # Prepare data for visualization
    visualization_data = {
        "directory": directory_path,
        "total_files": len(file_names),
        "total_clusters": len(clusters),
        "clusters": clusters,
        "files": [
            {"name": file_names[i], "cluster": cluster_labels_list[i]}
            for i in range(len(file_names))
        ]
    }
    
    # Add tree structure if provided
    if tree_structure is not None:
        visualization_data["tree"] = tree_structure

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Generate a unique filename based on timestamp
    timestamp = int(time.time())
    filename = f"clustering_results_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)

    # Save the data to JSON file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(visualization_data, f, indent=2, ensure_ascii=False)

    print(f"\nClustering results saved to: {filepath}")
    return filepath


def main():
    # Change working directory to the script's directory to ensure proper file resolution
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    parser = argparse.ArgumentParser(description='Perform hierarchical clustering on file names using Hugging Face embeddings')
    parser.add_argument('directory', type=str, help='Directory to scan for files')
    parser.add_argument('--model', type=str, default='BAAI/bge-large-zh-v1.5',
                        help='Model name for generating embeddings (default: BAAI/bge-large-zh-v1.5)')
    parser.add_argument('--max-clusters', type=int, default=50,
                        help='Maximum number of clusters (default: 50)')
    parser.add_argument('--token', type=str, default=None,
                        help='Hugging Face API token (optional, will use HF_TOKEN environment variable if not provided)')
    parser.add_argument('--include-hidden', type=bool, default=False,
                        help='Include hidden files and directories in the scan (default: False)')
    parser.add_argument('--visualize', type=bool, default=True,
                        help='Start a web server to visualize clustering results after completion (default: False)')
    parser.add_argument('--port', type=int, default=9292,
                        help='Port for the visualization server (default: 9292)')

    args = parser.parse_args()

    # Validate directory
    if not os.path.isdir(args.directory):
        print(f"Error: {args.directory} is not a valid directory.")
        return

    print(f"Scanning directory: {args.directory}")

    # Step 1: Scan directory and extract file names
    file_names = scan_directory(args.directory, include_hidden=args.include_hidden)
    print(f"Found {len(file_names)} files.")

    if len(file_names) == 0:
        print("No files found in the directory.")
        return

    if len(file_names) < 2:
        print("Only one file found. Clustering is not applicable.")
        return

    # Step 2: Generate embeddings for file names using Hugging Face API
    try:
        embeddings = get_embeddings(file_names, args.model, args.token)
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        return

    # Step 3: Perform hierarchical clustering
    try:
        clustering_model, cluster_labels = perform_hierarchical_clustering(embeddings, args.max_clusters)
        if clustering_model is None:
            return
    except Exception as e:
        print(f"Error performing clustering: {e}")
        return

    # Step 4: Generate tree structure for visualization (if needed)
    tree_structure = None
    try:
        tree_structure, _ = generate_cluster_tree(embeddings, args.max_clusters)
    except Exception as e:
        print(f"Error generating tree structure: {e}")

    # Step 5: Save clustering results to JSON file for visualization
    save_clustering_results(file_names, cluster_labels, args.directory, tree_structure)

    # Step 5: Display clustering results
    display_clusters(file_names, cluster_labels)

    # Step 6: Start visualization server if requested
    if args.visualize:
        print(f"\nStarting visualization server...")
        start_visualization_server(args.port)

        # Keep the main thread alive while the server is running
        try:
            import time
            print("Press Ctrl+C to stop the server and exit.")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")
            exit(0)


def start_visualization_server(port=8000):
    """
    Start the visualization server in a separate thread to avoid blocking
    """
    try:
        # Import server only when needed to avoid circular imports
        import threading
        from server import run_server

        # Start server in a separate thread
        server_thread = threading.Thread(target=run_server, args=(port,))
        server_thread.daemon = True
        server_thread.start()
        print(f"Visualization server started at http://localhost:{port}")
        print("Open your browser to view the clustering results.")
        return server_thread
    except ImportError:
        print("Error: server.py not found. Cannot start visualization server.")
        return None
    except Exception as e:
        print(f"Error starting visualization server: {e}")
        return None


if __name__ == "__main__":
    main()