import { HttpErrorResponse } from '@angular/common/http';
import { DecimalPipe, PercentPipe } from '@angular/common';
import { Component, inject, input, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { AdafApi } from './adaf-api.service';
import type {
  AdafComparison,
  EvaluationResponse,
  MovieSegmentRow,
  OpportunityResponse,
  SegmentResponse,
} from './adaf-api.service';

export type AdafTab = 'compare' | 'segments' | 'demand' | 'gaps' | 'opportunities' | 'evaluation';

interface MetricDef {
  key: string;
  label: string;
  percent: boolean;
  lowerIsBetter?: boolean;
}

@Component({
  selector: 'app-adaf-dashboard',
  imports: [FormsModule, DecimalPipe, PercentPipe],
  templateUrl: './adaf-dashboard.html',
  styleUrl: './adaf-dashboard.css',
})
export class AdafDashboard {
  private readonly api = inject(AdafApi);
  readonly users = input<number[]>([]);
  readonly genres = input<string[]>([]);

  readonly tabs: { id: AdafTab; label: string }[] = [
    { id: 'compare', label: 'Compare' },
    { id: 'segments', label: 'Audience segments' },
    { id: 'demand', label: 'Demand' },
    { id: 'gaps', label: 'Exposure gaps' },
    { id: 'opportunities', label: 'Opportunities' },
    { id: 'evaluation', label: 'Evaluation' },
  ];
  readonly tab = signal<AdafTab>('compare');
  readonly loading = signal(false);
  readonly error = signal('');

  userId = 1;
  limit = 10;
  genre = '';
  segmentFilter: number | null = null;
  demandCategory = 'strong';
  opportunitiesOnly = false;

  readonly comparison = signal<AdafComparison | null>(null);
  readonly segments = signal<SegmentResponse | null>(null);
  readonly demandRows = signal<MovieSegmentRow[] | null>(null);
  readonly gapRows = signal<MovieSegmentRow[] | null>(null);
  readonly opportunities = signal<OpportunityResponse | null>(null);
  readonly evaluation = signal<EvaluationResponse | null>(null);
  readonly expanded = signal<number | null>(null);

  readonly methodOrder = ['svd', 'knn', 'svd_raw_demand', 'svd_raw_gap', 'svd_conf_demand', 'svd_conf_gap', 'adaf_no_confidence', 'adaf'];

  metricDefs(k: number): MetricDef[] {
    return [
      { key: `ndcg@${k}`, label: `NDCG@${k}`, percent: false },
      { key: `precision@${k}`, label: `Precision@${k}`, percent: false },
      { key: `recall@${k}`, label: `Recall@${k}`, percent: false },
      { key: `f1@${k}`, label: `F1@${k}`, percent: false },
      { key: 'ranking_auc', label: 'Ranking AUC', percent: false },
      { key: 'catalog_coverage', label: 'Catalog coverage', percent: true },
      { key: 'tail_coverage', label: 'Tail coverage', percent: true },
      { key: 'long_tail_share', label: 'Long-tail share', percent: true },
      { key: 'avg_rec_popularity', label: 'Avg. popularity', percent: false, lowerIsBetter: true },
      { key: 'intra_list_diversity', label: 'Intra-list diversity', percent: false },
      { key: 'genre_diversity', label: 'Genres per list', percent: false },
      { key: 'exposure_gini', label: 'Exposure Gini', percent: false, lowerIsBetter: true },
      { key: 'demand_exposure_alignment', label: 'Demand–exposure alignment', percent: false },
      { key: 'segment_exposure_disparity', label: 'Segment disparity', percent: false, lowerIsBetter: true },
      { key: 'hdlp_exposure_share', label: 'HDLP exposure share', percent: true },
      { key: 'credible_underserved_recommended', label: 'HDLP movies recommended', percent: false },
    ];
  }

  ngOnInit(): void {
    if (this.users().length) this.userId = this.users()[0];
    this.runCompare();
  }

  select(tab: AdafTab): void {
    this.tab.set(tab);
    this.error.set('');
    const loaders: Record<AdafTab, () => void> = {
      compare: () => this.comparison() || this.runCompare(),
      segments: () => this.segments() || this.loadSegments(),
      demand: () => { this.loadSegmentsQuietly(); if (!this.demandRows()) this.loadDemand(); },
      gaps: () => { this.loadSegmentsQuietly(); if (!this.gapRows()) this.loadGaps(); },
      opportunities: () => this.opportunities() || this.loadOpportunities(),
      evaluation: () => this.evaluation() || this.loadEvaluation(),
    };
    loaders[tab]();
  }

  runCompare(): void {
    if (!Number.isInteger(this.userId) || this.userId < 1 || this.limit < 1 || this.limit > 30) {
      this.error.set('Choose a valid viewer and between 1 and 30 movies.');
      return;
    }
    this.fetch(this.api.compare(this.userId, this.limit, this.genre ? [this.genre] : []), (r) => {
      this.comparison.set(r);
      this.expanded.set(null);
    });
  }

  loadSegments(): void {
    this.fetch(this.api.segments(), (r) => this.segments.set(r));
  }

  loadDemand(): void {
    this.fetch(this.api.demand(this.segmentFilter, this.demandCategory), (r) => this.demandRows.set(r.rows));
  }

  loadGaps(): void {
    this.fetch(this.api.gaps(this.segmentFilter, this.opportunitiesOnly), (r) => this.gapRows.set(r.rows));
  }

  loadOpportunities(): void {
    this.fetch(this.api.opportunities(), (r) => this.opportunities.set(r));
  }

  loadEvaluation(): void {
    this.fetch(this.api.evaluation(), (r) => this.evaluation.set(r));
  }

  toggle(movieId: number): void {
    this.expanded.set(this.expanded() === movieId ? null : movieId);
  }

  metric(row: unknown, key: string): number | null {
    const value = (row as Record<string, unknown> | undefined)?.[key];
    return typeof value === 'number' ? value : null;
  }

  best(def: MetricDef): number | null {
    const res = this.evaluation()?.test_results;
    if (!res) return null;
    const values = this.methodOrder.map((m) => this.metric(res[m], def.key)).filter((v): v is number => v !== null);
    if (!values.length) return null;
    return def.lowerIsBetter ? Math.min(...values) : Math.max(...values);
  }

  barWidth(def: MetricDef, value: number | null): number {
    const res = this.evaluation()?.test_results;
    if (value === null || !res) return 0;
    const max = Math.max(...this.methodOrder.map((m) => this.metric(res[m], def.key) ?? 0));
    return max > 0 ? (value / max) * 100 : 0;
  }

  genreRows(seg: SegmentResponse['segments'][number]): { genre: string; lift: number; share: number; affinity: number }[] {
    return Object.entries(seg.genre_profile)
      .map(([genre, s]) => ({ genre, ...s }))
      .sort((a, b) => b.lift - a.lift)
      .slice(0, 6);
  }

  quadrants(): { name: string; count: number }[] {
    return Object.entries(this.opportunities()?.movie_quadrants ?? {}).map(([name, count]) => ({ name, count }));
  }

  segmentChoices(): { id: number; label: string }[] {
    return (this.segments()?.segments ?? []).filter((s) => s.segment >= 0).map((s) => ({ id: s.segment, label: s.label }));
  }

  private loadSegmentsQuietly(): void {
    if (!this.segments()) this.api.segments().subscribe({ next: (r) => this.segments.set(r), error: () => undefined });
  }

  private fetch<T>(request: import('rxjs').Observable<T>, done: (value: T) => void): void {
    this.loading.set(true);
    this.error.set('');
    request.subscribe({
      next: (value) => {
        done(value);
        this.loading.set(false);
      },
      error: (err: HttpErrorResponse) => {
        this.loading.set(false);
        this.error.set(
          typeof err.error?.error === 'string'
            ? err.error.error
            : err.status === 0
              ? 'Cannot reach the local Flask API. Start it on 127.0.0.1:5000 and retry.'
              : `The request failed (${err.status}).`,
        );
      },
    });
  }
}
