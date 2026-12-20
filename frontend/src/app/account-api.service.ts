import { HttpClient, HttpHeaders } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

export interface AccountUser {
  id: number;
  email: string;
  name: string;
  movielens_user_id: number;
}

export interface AuthResponse {
  user: AccountUser;
  token: string;
}

export interface Submission {
  id: number;
  movie_id: number;
  movie_title: string;
  predicted_rating: number;
  likely_to_like: boolean;
  created_at?: string;
}

/** Calls the PHP gateway's own endpoints (auth, sessions, result submissions). */
@Injectable({ providedIn: 'root' })
export class AccountApi {
  private readonly http = inject(HttpClient);

  register(body: { name: string; email: string; password: string; movielens_user_id: number }): Observable<AuthResponse> {
    return this.http.post<AuthResponse>('/api/auth/register', body);
  }

  login(email: string, password: string): Observable<AuthResponse> {
    return this.http.post<AuthResponse>('/api/auth/login', { email, password });
  }

  submit(token: string, movieId: number): Observable<{ submission: Submission }> {
    return this.http.post<{ submission: Submission }>('/api/submissions', { movie_id: movieId }, { headers: this.auth(token) });
  }

  submissions(token: string): Observable<{ submissions: Submission[] }> {
    return this.http.get<{ submissions: Submission[] }>('/api/submissions', { headers: this.auth(token) });
  }

  private auth(token: string): HttpHeaders {
    return new HttpHeaders({ Authorization: `Bearer ${token}` });
  }
}
