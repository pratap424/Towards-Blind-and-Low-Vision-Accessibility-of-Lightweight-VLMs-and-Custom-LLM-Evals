#!/usr/bin/env python3

"""
CSV Processing Utilities for Custom Metrics Evaluation
Handles CSV-based evaluation results and processing
"""

import pandas as pd
import json
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path

class CSVMetricsProcessor:
    """
    Utility class for processing CSV-based evaluation results
    and converting between different data formats used in the research.
    """
    
    def __init__(self):
        print("📊 CSV Metrics Processor initialized")
    
    def load_csv_results(self, csv_path: str) -> pd.DataFrame:
        """Load evaluation results from CSV file"""
        try:
            df = pd.read_csv(csv_path)
            print(f"✅ Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
            return df
        except Exception as e:
            print(f"❌ Error loading CSV file {csv_path}: {e}")
            return pd.DataFrame()
    
    def convert_csv_to_json(self, csv_path: str, output_path: str) -> bool:
        """Convert CSV results to JSON format"""
        try:
            df = self.load_csv_results(csv_path)
            if df.empty:
                return False
            
            # Convert to JSON
            json_data = df.to_dict('records')
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Converted CSV to JSON: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error converting CSV to JSON: {e}")
            return False
    
    def calculate_summary_statistics(self, df: pd.DataFrame, metric_columns: List[str]) -> Dict[str, Any]:
        """Calculate summary statistics for metric columns"""
        try:
            stats = {}
            
            for col in metric_columns:
                if col in df.columns:
                    # Convert to numeric, handling any non-numeric values
                    numeric_values = pd.to_numeric(df[col], errors='coerce').dropna()
                    
                    if len(numeric_values) > 0:
                        stats[col] = {
                            'mean': float(numeric_values.mean()),
                            'std': float(numeric_values.std()),
                            'min': float(numeric_values.min()),
                            'max': float(numeric_values.max()),
                            'count': int(len(numeric_values))
                        }
                    else:
                        stats[col] = {
                            'mean': 0.0,
                            'std': 0.0,
                            'min': 0.0,
                            'max': 0.0,
                            'count': 0
                        }
            
            return stats
            
        except Exception as e:
            print(f"❌ Error calculating statistics: {e}")
            return {}
    
    def process_charades_results(self, csv_path: str) -> Dict[str, Any]:
        """Process Charades dataset results from CSV"""
        try:
            df = self.load_csv_results(csv_path)
            if df.empty:
                return {}
            
            # Expected columns for Charades results
            metric_columns = ['Descriptive', 'Objective', 'Accurate', 'Clear']
            
            # Calculate statistics
            stats = self.calculate_summary_statistics(df, metric_columns)
            
            # Additional processing specific to Charades
            results = {
                'dataset': 'Charades',
                'total_videos': len(df),
                'statistics': stats,
                'raw_data': df.to_dict('records')
            }
            
            return results
            
        except Exception as e:
            print(f"❌ Error processing Charades results: {e}")
            return {}
    
    def process_avcaps_results(self, csv_path: str) -> Dict[str, Any]:
        """Process AVCaps dataset results from CSV"""
        try:
            df = self.load_csv_results(csv_path)
            if df.empty:
                return {}
            
            # Expected columns for AVCaps results
            metric_columns = ['Descriptive', 'Objective', 'Accurate', 'Clear']
            
            # Calculate statistics
            stats = self.calculate_summary_statistics(df, metric_columns)
            
            # Additional processing specific to AVCaps
            results = {
                'dataset': 'AVCaps',
                'total_videos': len(df),
                'statistics': stats,
                'raw_data': df.to_dict('records')
            }
            
            return results
            
        except Exception as e:
            print(f"❌ Error processing AVCaps results: {e}")
            return {}
    
    def merge_evaluation_results(self, results_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge multiple evaluation results"""
        try:
            merged = {
                'datasets': [],
                'total_videos': 0,
                'combined_statistics': {},
                'individual_results': results_list
            }
            
            for result in results_list:
                if 'dataset' in result:
                    merged['datasets'].append(result['dataset'])
                    merged['total_videos'] += result.get('total_videos', 0)
            
            return merged
            
        except Exception as e:
            print(f"❌ Error merging results: {e}")
            return {}

def main():
    """Main function for command line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="CSV Metrics Processing Utilities")
    parser.add_argument("--csv_file", type=str, help="Path to CSV file to process")
    parser.add_argument("--dataset", type=str, choices=['charades', 'avcaps'], help="Dataset type")
    parser.add_argument("--output", type=str, help="Output JSON file path")
    parser.add_argument("--convert_only", action="store_true", help="Only convert CSV to JSON")
    
    args = parser.parse_args()
    
    if not args.csv_file:
        print("❌ Please provide a CSV file path")
        return
    
    if not Path(args.csv_file).exists():
        print(f"❌ CSV file not found: {args.csv_file}")
        return
    
    processor = CSVMetricsProcessor()
    
    if args.convert_only:
        # Simple CSV to JSON conversion
        output_path = args.output or args.csv_file.replace('.csv', '.json')
        processor.convert_csv_to_json(args.csv_file, output_path)
    else:
        # Full processing based on dataset type
        if args.dataset == 'charades':
            results = processor.process_charades_results(args.csv_file)
        elif args.dataset == 'avcaps':
            results = processor.process_avcaps_results(args.csv_file)
        else:
            print("❌ Please specify dataset type (charades or avcaps)")
            return
        
        if results:
            output_path = args.output or f"{args.dataset}_processed_results.json"
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Processed results saved to: {output_path}")
            
            # Print summary
            if 'statistics' in results:
                print(f"\n📊 Summary Statistics:")
                for metric, stats in results['statistics'].items():
                    print(f"   {metric}: {stats['mean']:.3f} ± {stats['std']:.3f}")
        else:
            print("❌ Failed to process results")

if __name__ == "__main__":
    main()