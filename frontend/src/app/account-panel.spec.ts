import { TestBed } from '@angular/core/testing';
import { of } from 'rxjs';
import { AccountPanel } from './account-panel';
import { AccountApi } from './account-api.service';

describe('AccountPanel', () => {
  const user = { id: 1, email: 'ada@example.com', name: 'Ada', movielens_user_id: 42 };
  const api = {
    register: () => of({ user, token: 't' }),
    login: () => of({ user, token: 't' }),
    submit: () => of({ submission: {} }),
    submissions: () => of({ submissions: [{ id: 1, movie_id: 50, movie_title: 'Star Wars', predicted_rating: 4.3, likely_to_like: true }] }),
  };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AccountPanel],
      providers: [{ provide: AccountApi, useValue: api }],
    }).compileComponents();
  });

  it('rejects an invalid form without calling the API', () => {
    const c = TestBed.createComponent(AccountPanel).componentInstance;
    c.authenticate();
    expect(c.user()).toBeNull();
    expect(c.error()).toContain('valid email');
  });

  it('registers and loads the submission history', () => {
    const fixture = TestBed.createComponent(AccountPanel);
    const c = fixture.componentInstance;
    c.authForm.setValue({ name: 'Ada', movielensUserId: 42, email: 'ada@example.com', password: 'secret123' });
    c.authenticate();
    fixture.detectChanges();
    expect(c.user()?.name).toBe('Ada');
    expect((fixture.nativeElement as HTMLElement).textContent).toContain('Star Wars');
  });
});
