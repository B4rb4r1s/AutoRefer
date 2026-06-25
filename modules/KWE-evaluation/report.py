"""
Report Generator

Generates evaluation reports in multiple formats:
- Markdown
- HTML (with charts)
- CSV
- JSON
"""

import json
import csv
from pathlib import Path
from typing import Dict, List, Any
from dataclasses import dataclass

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


class ReportGenerator:
    """
    Generates evaluation reports in multiple formats.
    """

    def __init__(self, report_data: Dict[str, Any]):
        """
        Initialize with report data.

        Args:
            report_data: Dictionary from EvaluationReport.to_dict()
        """
        self.data = report_data
        self.methods = report_data.get('methods', {})
        self.config = report_data.get('config', {})
        self.num_documents = report_data.get('num_documents', 0)
        self.timestamp = report_data.get('timestamp', '')

    def generate_markdown(self, output_path: Path) -> str:
        """
        Generate Markdown report.

        Args:
            output_path: Output file path

        Returns:
            Markdown content
        """
        lines = [
            "# Keyword Extraction Evaluation Report",
            "",
            f"**Generated:** {self.timestamp}",
            f"**Documents evaluated:** {self.num_documents}",
            "",
            "## Configuration",
            "",
            f"- Dataset: `{self.config.get('dataset_path', 'N/A')}`",
            f"- Sample size: {self.config.get('sample_size', 'All')}",
            f"- Embedding model: {self.config.get('embedding_type', 'N/A')}",
            f"- K values: {self.config.get('k_values', [])}",
            "",
            "---",
            "",
            "## Results Summary",
            "",
        ]

        # Create comparison table
        lines.append("### Metrics Comparison (Partial Matching)")
        lines.append("")
        lines.append("| Method | P@10 | R@10 | F1@10 | MAP | Coverage |")
        lines.append("|--------|------|------|-------|-----|----------|")

        for name, method in self.methods.items():
            # Use partial matching (best for phrase vs word comparison)
            metrics = method.get('metrics', {}).get('partial', method.get('metrics', {}).get('lemma', {}))
            coverage = method.get('coverage_scores', {}).get('abstract_coverage', 0)

            # Handle both int and string keys (10 or '10')
            p_at_k = metrics.get('precision_at_k', {})
            r_at_k = metrics.get('recall_at_k', {})
            f1_at_k = metrics.get('f1_at_k', {})

            p10 = p_at_k.get(10, p_at_k.get('10', 0))
            r10 = r_at_k.get(10, r_at_k.get('10', 0))
            f10 = f1_at_k.get(10, f1_at_k.get('10', 0))
            map_score = metrics.get('map_score', 0)

            lines.append(
                f"| {name.upper()} | {p10:.4f} | {r10:.4f} | {f10:.4f} | "
                f"{map_score:.4f} | {coverage:.4f} |"
            )

        lines.append("")
        lines.append("---")
        lines.append("")

        # Detailed results per method
        lines.append("## Detailed Results")
        lines.append("")

        for name, method in self.methods.items():
            lines.append(f"### {name.upper()}")
            lines.append("")

            if method.get('extraction_time', 0) > 0:
                lines.append(f"**Extraction time:** {method['extraction_time']:.2f}s")
                lines.append("")

            # Metrics by match type
            for match_type, metrics in method.get('metrics', {}).items():
                lines.append(f"#### {match_type.capitalize()} Matching")
                lines.append("")
                lines.append(f"- **Precision:** {metrics.get('precision_mean', 0):.4f}")
                lines.append(f"- **Recall:** {metrics.get('recall_mean', 0):.4f}")
                lines.append(f"- **F1:** {metrics.get('f1_mean', 0):.4f}")
                lines.append(f"- **MAP:** {metrics.get('map_score', 0):.4f}")
                lines.append(f"- **Hit Rate:** {metrics.get('hit_rate', 0):.4f}")
                lines.append("")

                # P@K table
                lines.append("| K | P@K | R@K | F1@K |")
                lines.append("|---|-----|-----|------|")

                p_at_k = metrics.get('precision_at_k', {})
                r_at_k = metrics.get('recall_at_k', {})
                f1_at_k = metrics.get('f1_at_k', {})

                for k in sorted(p_at_k.keys(), key=int):
                    lines.append(
                        f"| {k} | {p_at_k.get(k, 0):.4f} | "
                        f"{r_at_k.get(k, 0):.4f} | {f1_at_k.get(k, 0):.4f} |"
                    )

                lines.append("")

            # Coverage scores
            if method.get('coverage_scores'):
                lines.append("#### Semantic Coverage")
                lines.append("")
                for metric, value in method['coverage_scores'].items():
                    lines.append(f"- **{metric}:** {value:.4f}")
                lines.append("")

            lines.append("---")
            lines.append("")

        content = "\n".join(lines)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)

        return content

    def generate_csv(self, output_path: Path):
        """
        Generate CSV with metrics.

        Args:
            output_path: Output file path
        """
        rows = []

        for name, method in self.methods.items():
            for match_type, metrics in method.get('metrics', {}).items():
                row = {
                    'method': name,
                    'match_type': match_type,
                    'precision_mean': metrics.get('precision_mean', 0),
                    'recall_mean': metrics.get('recall_mean', 0),
                    'f1_mean': metrics.get('f1_mean', 0),
                    'map_score': metrics.get('map_score', 0),
                    'hit_rate': metrics.get('hit_rate', 0),
                }

                # Add P@K, R@K, F1@K
                for k in metrics.get('precision_at_k', {}).keys():
                    row[f'P@{k}'] = metrics['precision_at_k'].get(k, 0)
                    row[f'R@{k}'] = metrics['recall_at_k'].get(k, 0)
                    row[f'F1@{k}'] = metrics['f1_at_k'].get(k, 0)

                # Add coverage
                row['abstract_coverage'] = method.get('coverage_scores', {}).get('abstract_coverage', 0)
                row['keyword_diversity'] = method.get('coverage_scores', {}).get('keyword_diversity', 0)

                # Add extraction time (same for all match types of a method)
                row['extraction_time_sec'] = method.get('extraction_time', 0)

                rows.append(row)

        if rows:
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

    def generate_html(self, output_path: Path):
        """
        Generate HTML report with charts.

        Args:
            output_path: Output file path
        """
        # Prepare data for charts
        methods = list(self.methods.keys())
        p10_values = []
        f1_values = []
        coverage_values = []

        for name in methods:
            method = self.methods[name]
            # Use partial matching (best for phrase vs word comparison)
            metrics = method.get('metrics', {}).get('partial', method.get('metrics', {}).get('lemma', {}))
            p_at_k = metrics.get('precision_at_k', {})
            f1_at_k = metrics.get('f1_at_k', {})
            p10_values.append(p_at_k.get(10, p_at_k.get('10', 0)))
            f1_values.append(f1_at_k.get(10, f1_at_k.get('10', 0)))
            coverage_values.append(
                method.get('coverage_scores', {}).get('abstract_coverage', 0)
            )

        # Generate chart HTML
        chart_html = ""

        if PLOTLY_AVAILABLE:
            # Create comparison bar chart
            fig = go.Figure(data=[
                go.Bar(name='P@10', x=methods, y=p10_values),
                go.Bar(name='F1@10', x=methods, y=f1_values),
                go.Bar(name='Coverage', x=methods, y=coverage_values)
            ])
            fig.update_layout(
                title='Method Comparison',
                barmode='group',
                yaxis_title='Score',
                template='plotly_white'
            )
            chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')

        elif MATPLOTLIB_AVAILABLE:
            # Fallback to matplotlib
            import io
            import base64

            fig, ax = plt.subplots(figsize=(10, 6))
            x = range(len(methods))
            width = 0.25

            ax.bar([i - width for i in x], p10_values, width, label='P@10')
            ax.bar(x, f1_values, width, label='F1@10')
            ax.bar([i + width for i in x], coverage_values, width, label='Coverage')

            ax.set_ylabel('Score')
            ax.set_title('Method Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels([m.upper() for m in methods])
            ax.legend()

            # Convert to base64
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            img_base64 = base64.b64encode(buf.read()).decode('utf-8')
            plt.close()

            chart_html = f'<img src="data:image/png;base64,{img_base64}" alt="Comparison Chart">'

        # Build HTML
        html_content = f"""<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Keyword Extraction Evaluation Report</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        h3 {{ color: #666; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background: #4CAF50;
            color: white;
        }}
        tr:hover {{ background: #f5f5f5; }}
        .chart-container {{
            margin: 30px 0;
        }}
        .metric {{
            display: inline-block;
            padding: 10px 20px;
            margin: 5px;
            background: #e3f2fd;
            border-radius: 4px;
        }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            color: #1976D2;
        }}
        .metric-label {{
            font-size: 12px;
            color: #666;
        }}
        .timestamp {{
            color: #999;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Keyword Extraction Evaluation Report</h1>
        <p class="timestamp">Generated: {self.timestamp} | Documents: {self.num_documents}</p>

        <h2>Methods Comparison</h2>
        <div class="chart-container">
            {chart_html}
        </div>

        <h2>Metrics Summary (Partial Matching)</h2>
        <table>
            <tr>
                <th>Method</th>
                <th>P@10</th>
                <th>R@10</th>
                <th>F1@10</th>
                <th>MAP</th>
                <th>Coverage</th>
            </tr>
"""

        for name, method in self.methods.items():
            # Use partial matching (best for phrase vs word comparison)
            metrics = method.get('metrics', {}).get('partial', method.get('metrics', {}).get('lemma', {}))
            coverage = method.get('coverage_scores', {}).get('abstract_coverage', 0)

            # Handle both int and string keys
            p_at_k = metrics.get('precision_at_k', {})
            r_at_k = metrics.get('recall_at_k', {})
            f1_at_k = metrics.get('f1_at_k', {})

            p10 = p_at_k.get(10, p_at_k.get('10', 0))
            r10 = r_at_k.get(10, r_at_k.get('10', 0))
            f10 = f1_at_k.get(10, f1_at_k.get('10', 0))
            map_score = metrics.get('map_score', 0)

            html_content += f"""
            <tr>
                <td><strong>{name.upper()}</strong></td>
                <td>{p10:.4f}</td>
                <td>{r10:.4f}</td>
                <td>{f10:.4f}</td>
                <td>{map_score:.4f}</td>
                <td>{coverage:.4f}</td>
            </tr>
"""

        html_content += """
        </table>

        <h2>Detailed Results</h2>
"""

        for name, method in self.methods.items():
            html_content += f"""
        <h3>{name.upper()}</h3>
        <div class="metrics-grid">
"""
            for match_type, metrics in method.get('metrics', {}).items():
                html_content += f"""
            <h4>{match_type.capitalize()} Matching</h4>
            <div>
                <span class="metric">
                    <span class="metric-value">{metrics.get('precision_mean', 0):.3f}</span>
                    <span class="metric-label">Precision</span>
                </span>
                <span class="metric">
                    <span class="metric-value">{metrics.get('recall_mean', 0):.3f}</span>
                    <span class="metric-label">Recall</span>
                </span>
                <span class="metric">
                    <span class="metric-value">{metrics.get('f1_mean', 0):.3f}</span>
                    <span class="metric-label">F1</span>
                </span>
                <span class="metric">
                    <span class="metric-value">{metrics.get('map_score', 0):.3f}</span>
                    <span class="metric-label">MAP</span>
                </span>
            </div>
"""

            html_content += """
        </div>
"""

        html_content += """
    </div>
</body>
</html>
"""

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

    def generate_all(self, output_dir: Path):
        """
        Generate all report formats.

        Args:
            output_dir: Output directory
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # JSON
        json_path = output_dir / "report.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

        # Markdown
        md_path = output_dir / "report.md"
        self.generate_markdown(md_path)

        # CSV
        csv_path = output_dir / "metrics.csv"
        self.generate_csv(csv_path)

        # HTML
        html_path = output_dir / "report.html"
        self.generate_html(html_path)

        return {
            'json': json_path,
            'markdown': md_path,
            'csv': csv_path,
            'html': html_path
        }
