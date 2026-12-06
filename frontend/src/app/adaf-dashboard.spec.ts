import { TestBed } from '@angular/core/testing';
import { of, throwError } from 'rxjs';
import { AdafDashboard } from './adaf-dashboard';
import { AdafApi } from './adaf-api.service';

const rec = (id: number, title: string, extra: object = {}) => ({
  rank: 1, movie_id: id, title, year: 1995, genres: 'Drama', predicted_rating: 4.4, svd_rank: 7, knn_score: 4.1,
  demand: 0.8, demand_lcb: 0.7, demand_confidence: 0.9, demand_category: 'strong', segment_ratings: 40,
  segment_positive: 32, simulated_exposure: 0.01, exposure_gap: 0.6, is_opportunity: true, adaf_score: 0.9,
  score_breakdown: { relevance: 0.7, demand: 0, gap: 0.2 }, rating_count: 50, is_long_tail: true,
  explanation: 'Promoted because users in your segment show strong positive preference for it.', ...extra,
});

function setup(api: Partial<AdafApi>) {
  TestBed.configureTestingModule({ imports: [AdafDashboard], providers: [{ provide: AdafApi, useValue: api }] });
  const fixture = TestBed.createComponent(AdafDashboard);
  fixture.componentRef.setInput('users', [1, 2]);
  fixture.componentRef.setInput('genres', ['Drama']);
  fixture.detectChanges();
  return fixture;
}

describe('AdafDashboard', () => {
  it('renders the three-way comparison with an API-generated explanation', () => {
    const fixture = setup({
      compare: () => of({
        user_id: 1, segment: 0, segment_label: 'Drama-Romance-oriented audience', user_ratings: 272, sparse_history: false,
        weights: { relevance: 0.85, demand: 0, exposure_gap: 0.15 },
        svd: [rec(1, 'Svd Movie')], knn: [rec(2, 'Knn Movie')], adaf: [rec(3, 'Adaf Movie')],
      }) as never,
    });
    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('Drama-Romance-oriented audience');
    expect(el.textContent).toContain('Svd Movie');
    expect(el.textContent).toContain('Knn Movie');
    (el.querySelector('button.movie') as HTMLButtonElement).click();
    fixture.detectChanges();
    expect(el.textContent).toContain('Promoted because users in your segment');
  });

  it('shows the API error message for unknown users', () => {
    const fixture = setup({ compare: () => throwError(() => ({ status: 404, error: { error: 'Unknown user_id: 5.' } })) as never });
    expect((fixture.nativeElement as HTMLElement).textContent).toContain('Unknown user_id: 5.');
  });

  it('shows an empty-state message when no movies match', () => {
    const fixture = setup({
      compare: () => of({ user_id: 1, segment: 0, segment_label: 'x', user_ratings: 3, sparse_history: true,
        weights: { relevance: 1, demand: 0, exposure_gap: 0 }, svd: [], knn: [], adaf: [] }) as never,
    });
    const text = (fixture.nativeElement as HTMLElement).textContent ?? '';
    expect(text).toContain('No unseen movies match');
    expect(text).toContain('sparse history');
  });
});
