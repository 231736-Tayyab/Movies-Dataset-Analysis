import { HttpClient, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export interface AdafRecommendation {
  rank: number;
  movie_id: number;
  title: string;
  year: number | null;
  genres: string;
  predicted_rating: number;
  svd_rank: number;
  knn_score: number | null;
  demand: number;
  demand_lcb: number;
  demand_confidence: number;
  demand_category: 'strong' | 'potential' | 'weak' | 'insufficient';
  segment_ratings: number;
  segment_positive: number;
  simulated_exposure: number | null;
  exposure_gap: number | null;
  is_opportunity: boolean;
  adaf_score: number;
  score_breakdown: { relevance: number; demand: number; gap: number };
  rating_count: number;
  is_long_tail: boolean;
  explanation: string;
}

export interface AdafComparison {
  user_id: number;
  segment: number;
  segment_label: string;
  user_ratings: number;
  sparse_history: boolean;
  weights: { relevance: number; demand: number; exposure_gap: number };
  svd: AdafRecommendation[];
  knn: AdafRecommendation[];
  adaf: AdafRecommendation[];
}

export interface GenreStat {
  share: number;
  lift: number;
  affinity: number;
}

export interface Segment {
  segment: number;
  label: string;
  description: string;
  size: number;
  share_of_users: number;
  mean_rating: number;
  median_ratings_per_user: number;
  top_genres: string[];
  genre_profile: Record<string, GenreStat>;
}

export interface SegmentResponse {
  k: number;
  genres: string[];
  selection: { k: number; silhouette: number; min_size: number; valid: boolean }[];
  segments: Segment[];
}

/** Shared row shape of the demand / gap / opportunity tables (fields vary per table). */
export interface MovieSegmentRow {
  movie_id: number;
  title: string;
  genres: string;
  segment: number;
  segment_label: string;
  rating_count: number;
  is_long_tail: boolean;
  n: number;
  k?: number;
  demand: number;
  demand_lcb: number;
  raw_rate?: number | null;
  confidence: number;
  category: string;
  exposure_rate?: number | null;
  gap?: number | null;
  demand_pct?: number | null;
  exposure_pct?: number | null;
  is_opportunity?: boolean;
  opportunity_score?: number;
  reason?: string;
}

export interface OpportunityResponse {
  opportunities: MovieSegmentRow[];
  n_opportunities: number;
  n_unique_opportunity_movies: number;
  movie_quadrants: Record<string, number>;
  underserved_segments: {
    segment: number;
    label: string;
    size: number;
    strong_demand_movies: number;
    opportunities: number;
    mean_gap_strong: number | null;
    baseline_slots_on_strong_demand: number;
  }[];
  genre_representation: {
    genre: string;
    credible_demand_share: number;
    baseline_slot_share: number;
    representation_ratio: number | null;
  }[];
}

export type MetricRow = Record<string, number | null | object>;

export interface EvaluationResponse {
  protocol: Record<string, unknown> & { k: number; split: string; weight_selection: string; exposure_note: string };
  leakage_checks: Record<string, unknown>;
  test_results: Record<string, MetricRow>;
  labels: Record<string, string>;
  selected_config: { w_demand: number; w_gap: number; n_min: number; k: number };
  segment_analysis: Record<string, number | string>[];
  tuning: { sensitivity_n_min: Record<string, number>[] };
}

@Injectable({ providedIn: 'root' })
export class AdafApi {
  private readonly http = inject(HttpClient);

  compare(userId: number, limit: number, genres: string[] = []): Observable<AdafComparison> {
    return this.http.post<AdafComparison>('/api/adaf/compare', { user_id: userId, limit, genres });
  }

  segments(): Observable<SegmentResponse> {
    return this.http.get<SegmentResponse>('/api/adaf/segments');
  }

  demand(segment: number | null, category: string, limit = 25): Observable<{ rows: MovieSegmentRow[] }> {
    let params = new HttpParams().set('limit', limit);
    if (segment !== null) params = params.set('segment', segment);
    if (category) params = params.set('category', category);
    return this.http.get<{ rows: MovieSegmentRow[] }>('/api/adaf/demand', { params });
  }

  gaps(segment: number | null, opportunitiesOnly: boolean, limit = 25): Observable<{ rows: MovieSegmentRow[]; k: number }> {
    let params = new HttpParams().set('limit', limit).set('opportunities_only', opportunitiesOnly);
    if (segment !== null) params = params.set('segment', segment);
    return this.http.get<{ rows: MovieSegmentRow[]; k: number }>('/api/adaf/exposure-gaps', { params });
  }

  opportunities(limit = 25): Observable<OpportunityResponse> {
    return this.http.get<OpportunityResponse>('/api/adaf/opportunities', { params: { limit } });
  }

  evaluation(): Observable<EvaluationResponse> {
    return this.http.get<EvaluationResponse>('/api/adaf/evaluation');
  }
}
