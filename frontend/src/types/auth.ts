export type UserRole = "inspector" | "qa_lead" | "admin";

export interface UserProfile {
  id: string;
  full_name: string;
  email: string;
  role: UserRole | string;
  is_active: boolean;
  created_at: string;
  last_login_at: string | null;
}

export interface AuthSessionResponse {
  authenticated: boolean;
  user: UserProfile;
  csrf_token: string;
  expires_at: string;
  remember_me: boolean;
}

export interface LogoutResponse {
  status: "logged_out";
}

export interface LoginInput {
  email: string;
  password: string;
  remember_me?: boolean;
}

export interface RegisterInput {
  full_name: string;
  email: string;
  password: string;
  confirm_password: string;
}
